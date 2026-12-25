#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for validation_status.py's detached jobs (`run|probe --detach`, `wait`).

Run directly; exits non-zero on failure. Select suites via argv:
    python _test_validation_job.py detach wait active reattach
    python _test_validation_job.py killtree-win        # Windows only (SKIP elsewhere)
    python _test_validation_job.py killtree-posix      # Linux only (SKIP elsewhere)
    python _test_validation_job.py leader-win          # Windows only: worker killed -> case tree gone
    python _test_validation_job.py leader-posix        # Linux only: worker TERM / HUP / KILL -> case group gone
    python _test_validation_job.py stale lost         # dead / hung / reused-pid worker; recorded child groups killed

Fixtures are throwaway git repos whose cases run `python fx.py <secs> <rc>`: no GPU, no network.
Every poll loop below has a deadline and every spawn is a fixed, counted call: nothing relies on a
timeout to stop it.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SCRIPT = (HERE / ".." / "validation_status.py").resolve()
PY = os.environ.get("PYTHON", sys.executable)

_FX = (
    "import sys, time\n"
    "print('fixture start', flush=True)\n"
    "time.sleep(float(sys.argv[1]))\n"
    "print('fixture end', flush=True)\n"
    "sys.exit(int(sys.argv[2]))\n"
)

_CASE_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new - test fixture"
    tier: {tier}
    est_min: 1
    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
"""

_REPOS: list[Path] = []


def expect(cond: bool, msg: str, detail: str = "") -> None:
    """`detail` is printed only on failure, so a PASS line is exactly `PASS: <msg>`."""
    if not cond:
        print(f"FAIL: {msg} {detail}".rstrip(), file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8")


def _env(extra: dict | None = None) -> dict:
    env = os.environ.copy()
    for key in (
        "LAIATH_VALIDATION_BASE", "LAIATH_HEADLESS_GOAL", "LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE",
        "LAIATH_GPU_PROBE", "LAIATH_GPU_EXPECT", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER",
    ):
        env.pop(key, None)
    if extra:
        env.update(extra)
    return env


def _vs(repo: Path, *args: str, env_extra: dict | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PY, str(SCRIPT), *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
        env=_env(env_extra), timeout=timeout,
    )


def _fixture(cases: list[tuple[str, int, int, str]]) -> tuple[Path, Path]:
    """A throwaway repo + task dir; `cases` = (id, sleep secs, exit code, tier)."""
    repo = Path(tempfile.mkdtemp(prefix="vjob-test-"))
    _REPOS.append(repo)
    (repo / ".laiath").mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.fsmonitor", "false")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    (repo / "fx.py").write_text(_FX, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    py = Path(PY).as_posix()
    body = "".join(
        _CASE_TMPL.format(cid=cid, tier=tier, cmd=f"'{py}' fx.py {secs} {rc}") for cid, secs, rc, tier in cases
    )
    task = repo / ".laiath" / "tasks" / "job-task"
    task.mkdir(parents=True)
    (task / "validation-testset.yaml").write_text(
        "schema: validation-testset/v1\n"
        "task: t\n"
        "task_type: [MAINT]\n"
        "target: {model: n/a, gguf: n/a, profiles: []}\n"
        "deps: [\"nope-this-path-does-not-exist/**\"]\n"
        "deps_exclude: []\n"
        "coverage: []\n"
        "mandatory: {}\n"
        "cases:\n" + body,
        encoding="utf-8",
    )
    return repo, task


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return re.search(rf"\b{pid}\b", r.stdout or "") is not None
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def _ppid(pid: int) -> int | None:
    if sys.platform == "win32":
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').ParentProcessId"],
            capture_output=True, text=True,
        )
        out = (r.stdout or "").strip()
        return int(out) if out.isdigit() else None
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _descendants(root: int) -> list[int]:
    """Linux /proc ppid walk from `root` (children before parents)."""
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            pp = _ppid(int(entry.name))
            if pp is not None:
                children.setdefault(pp, []).append(int(entry.name))
    order: list[int] = []
    todo = [root]
    for _ in range(100000):  # bounded walk
        if not todo:
            break
        cur = todo.pop()
        for c in children.get(cur, []):
            order.append(c)
            todo.append(c)
    return list(reversed(order))


def _kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        return
    for p in _descendants(pid) + [pid]:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass


def _wait_for(cond, secs: float, step: float = 0.1) -> bool:
    deadline = time.monotonic() + secs
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(step)
    return bool(cond())


def _job(task: Path) -> dict | None:
    try:
        return json.loads((task / ".validation-job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _stop_jobs() -> None:
    for repo in _REPOS:
        job = _job(repo / ".laiath" / "tasks" / "job-task")
        if job and job.get("exit_code") is None and _alive(int(job.get("pid", 0))):
            _kill_tree(int(job["pid"]))


_PGIDS: list[int] = []  # leader-posix fake-ssh groups, ended at exit if a row failed before they ended
_ROOTS: list[int] = []  # sleeper trees the lost suite started, ended at exit if a row failed before they ended


def _cleanup() -> None:
    _stop_jobs()
    for root in _ROOTS:
        _kill_tree(root)
    for pgid in _PGIDS:
        if pgid > 1:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (OSError, AttributeError):
                pass
    for repo in _REPOS:
        shutil.rmtree(repo, ignore_errors=True)


atexit.register(_cleanup)


def _start(repo: Path, task: Path, *call: str, env_extra: dict | None = None) -> tuple[int, int, str]:
    """`run <task> ... --detach --max 0`; -> (launcher rc, worker pid, stdout)."""
    cp = _vs(repo, *call[:1], str(task), *call[1:], "--detach", "--max", "0", env_extra=env_extra, timeout=60)
    m = re.search(r"JOB-STARTED pid=(\d+)", cp.stdout)
    return cp.returncode, int(m.group(1)) if m else 0, cp.stdout


# =============================================================================
# detach
# =============================================================================

def test_detach() -> None:
    """Pre-fix failure: `run --detach` does not exist, argparse exits 2 (plan section G)."""
    repo, task = _fixture([("C1", 3, 0, "smoke"), ("C2", 60, 0, "smoke")])
    launcher = subprocess.Popen(
        [PY, str(SCRIPT), "run", str(task), "C1", "--detach", "--max", "60"], cwd=repo,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", env=_env(),
    )
    ok = _wait_for(lambda: _job(task) is not None, 30)
    job = _job(task) or {}
    expect(ok and "pid" in job, "detach: job file appears")
    wpid = int(job["pid"])
    wp_ppid = _ppid(wpid)
    in_own_session = sys.platform == "win32" or os.getpgid(wpid) == wpid
    expect(wpid != launcher.pid and wp_ppid != launcher.pid and in_own_session,
           "detach: worker outside launcher tree")
    expect(job.get("argv") == ["run", str(task), "C1"] and "--timeout" not in job.get("argv", []),
           "detach: argv forwarded", f"(got {job.get('argv')!r})")
    out, _ = launcher.communicate(timeout=60)
    expect(launcher.returncode == 0 and "WAIT-DONE exit=0" in out and "JOB-STARTED" in out,
           f"detach: launcher waits inline and returns the job exit code (rc={launcher.returncode}, out={out!r})")

    repo2, task2 = _fixture([("C2", 60, 0, "smoke")])
    try:
        cp = _vs(repo2, "run", str(task2), "C2", "--detach", "--max", "0", timeout=15)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
        cp = None
    expect(not timed_out, "detach: launcher returns with piped stdout")  # RT-01 / RT-42
    expect("JOB-STARTED" in cp.stdout and cp.returncode == 9 and (_job(task2) or {}).get("exit_code") is None,
           f"detach: launcher reports JOB-STARTED while the job is live (rc={cp.returncode}, out={cp.stdout!r})")
    _stop_jobs()


# =============================================================================
# wait
# =============================================================================

def test_wait() -> None:
    """Pre-fix failure: `wait` does not exist (argparse exit 2), and without a default max a forgotten
    `--max` would outlive the Bash default timeout (plan section G, RT-05)."""
    # bounded return
    repo, task = _fixture([("C1", 20, 0, "smoke")])
    rc, wpid, _ = _start(repo, task, "run", "C1")
    t0 = time.monotonic()
    cp = _vs(repo, "wait", str(task), "--max", "2", timeout=60)
    wall = time.monotonic() - t0
    expect(cp.returncode == 9 and "WAIT-RUNNING" in cp.stdout and wall < 10,
           "wait: bounded return exit 9", f"(rc={cp.returncode}, wall={wall:.1f}s, out={cp.stdout!r})")
    _stop_jobs()

    # default max 90, WAIT-ATTACH first
    repo, task = _fixture([("C1", 3, 0, "smoke")])
    rc, wpid, _ = _start(repo, task, "run", "C1")
    cp = _vs(repo, "wait", str(task), timeout=80)
    lines = cp.stdout.splitlines()
    expect(bool(lines) and re.fullmatch(rf"WAIT-ATTACH pid={wpid} max=90", lines[0]) is not None
           and cp.returncode == 0 and any(l.startswith("WAIT-DONE exit=0") for l in lines),
           "wait: default max 90", f"(rc={cp.returncode}, out={cp.stdout!r})")

    # concurrent observers
    repo, task = _fixture([("C1", 5, 0, "smoke")])
    rc, wpid, started_out = _start(repo, task, "run", "C1", env_extra={"LAIATH_VS_HEARTBEAT_S": "2"})
    results: list[tuple[int, str]] = []

    def observer() -> None:
        text = ""
        last = -1
        for _ in range(40):  # bounded: at most 40 x `--max 1`
            c = _vs(repo, "wait", str(task), "--max", "1", timeout=60)
            text += c.stdout
            last = c.returncode
            if last != 9:
                break
        results.append((last, text))

    threads = [threading.Thread(target=observer) for _ in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=150)
    expect(len(results) == 2, "wait: both observers returned")
    job = _job(task) or {}
    log_text = (task / str(job.get("log", ""))).read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    log_lines = {l for l in log_text.splitlines() if l.strip()}
    streamed = {l for t in [started_out] + [t for _, t in results] for l in t.splitlines()
                if l.strip() and not l.startswith(("WAIT-", "JOB-"))}
    strays = list(task.glob(".validation-job.json.*.tmp"))
    expect(all(r == 0 and "WAIT-DONE exit=0" in t and "JOB-LOST" not in t for r, t in results)
           and log_lines and streamed == log_lines
           and job.get("pid") == wpid and job.get("exit_code") == 0 and not strays,
           "wait: concurrent observers both WAIT-DONE",
           f"(results={results!r}, log={sorted(log_lines)!r}, job={job!r})")

    # done exit code forwarded: a sweep whose only case fails exits 7 (job outlives >= 3 waits)
    repo, task = _fixture([("C1", 6, 1, "smoke")])
    cp = _vs(repo, "run", str(task), "--tier", "tier0", "--detach", "--max", "0", timeout=60)
    calls = 0
    last = None
    for _ in range(60):  # bounded
        last = _vs(repo, "wait", str(task), "--max", "1", timeout=60)
        calls += 1
        if last.returncode != 9:
            break
    again = _vs(repo, "wait", str(task), "--max", "1", timeout=60)
    expect(calls >= 3 and last.returncode == 7 and "WAIT-DONE exit=7" in last.stdout
           and again.returncode == 7 and "WAIT-DONE exit=7" in again.stdout,
           "wait: done exit code forwarded",
           f"(calls={calls}, rc={last.returncode}, out={last.stdout!r}, again={again.stdout!r})")


# =============================================================================
# active
# =============================================================================

def test_active() -> None:
    """Pre-fix failure: `--detach` does not exist; once it does, a second launch during a live job must
    not start a second worker (plan section G). Pre-fix (FIX1): a plain `run` beside the live job started a
    second runner anyway."""
    repo, task = _fixture([("C1", 20, 0, "smoke")])
    rc, wpid, _ = _start(repo, task, "run", "C1")
    cp = _vs(repo, "run", str(task), "C1", "--detach", "--max", "0", timeout=60)
    logs = list((task / "runs").glob("job-*.log"))
    expect(cp.returncode == 6 and "RUN-ACTIVE" in cp.stdout and "JOB-STARTED" not in cp.stdout
           and (_job(task) or {}).get("pid") == wpid and _alive(wpid) and len(logs) == 1,
           "active: second detach refused exit 6", f"(rc={cp.returncode}, out={cp.stdout!r})")
    # a plain (non-detached) run is refused the same way while the job is live (RT-08 a)
    cp = _vs(repo, "run", str(task), "C1", timeout=60)
    logs = list((task / "runs").glob("job-*.log"))
    expect(cp.returncode == 6 and "RUN-ACTIVE" in cp.stdout and (_job(task) or {}).get("pid") == wpid
           and _alive(wpid) and len(logs) == 1,
           "active: plain run refused exit 6", f"(rc={cp.returncode}, out={cp.stdout!r})")
    _stop_jobs()


# =============================================================================
# stale / lost (plan section C1/C2: worker identity, JOB-HUNG, JOB-LOST kills the recorded child groups)
# =============================================================================

_VS = None


def _proc_start(pid: int) -> str:
    """validation_status._proc_start, loaded by path (the same token the worker records as `pid_start`)."""
    global _VS
    if _VS is None:
        import importlib.util
        sys.path.insert(0, str(SCRIPT.parent))  # validation_status.py imports the sibling `common` package
        spec = importlib.util.spec_from_file_location("vs_mod_job", SCRIPT)
        _VS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_VS)
    return _VS._proc_start(pid)


def _iso(ago_s: int = 0) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=ago_s)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dead_pid() -> int:
    p = subprocess.Popen([PY, "-c", "pass"])
    p.wait(timeout=30)
    return p.pid


def _put(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".test.tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    for _ in range(40):  # bounded: Windows refuses the replace while a reader has the target open
        try:
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.05)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_job(task: Path, pid: int, pid_start: str = "1", child: dict | None = None, hb_ago: int = 0) -> None:
    """A job file as the worker would have left it: no `exit_code`."""
    (task / "runs").mkdir(exist_ok=True)
    (task / "runs" / "job-fake.log").write_text("fake job log\n", encoding="utf-8")
    _put(task / ".validation-job.json", {
        "pid": pid, "pid_start": pid_start, "argv": ["run", str(task), "C1"], "log": "runs/job-fake.log",
        "started_at": _iso(600), "heartbeat_at": _iso(hb_ago), "case": "C1", "child": child,
        "exit_code": None, "ended_at": None,
    })


def _write_marker(task: Path, pid: int, child_pid: int | None = None, child_start: str | None = None) -> None:
    m = {"case": "C1", "started_at": _iso(600), "pid": pid, "cmd": "x", "tier": "smoke", "at_base": False}
    if child_pid:
        m.update(child_pid=child_pid, child_start=child_start)
    _put(task / ".validation-running.json", m)


def _spawn_tree(repo: Path, out: Path) -> subprocess.Popen:
    """A case-like sleeper tree (tree.py + its kid) in its own group / session, not a child of any worker."""
    (repo / "tree.py").write_text(_TREE, encoding="utf-8")
    (repo / "kid.py").write_text(_KID, encoding="utf-8")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    p = subprocess.Popen([PY, "tree.py", str(out), "0"], cwd=repo, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    _ROOTS.append(p.pid)
    return p


def test_stale() -> None:
    """Pre-fix failure: liveness was a bare pid test, so a pid that was reused or a worker silent for minutes looked
    healthy or was cleared blind; a stale clear never touched the recorded case group (plan section C1, RT-03)."""
    # a job file and marker naming a dead pid: the next --detach clears both and runs
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    dead = _dead_pid()
    _write_job(task, dead)
    _write_marker(task, dead)
    cp = _vs(repo, "run", str(task), "C1", "--detach", "--max", "60", timeout=120)
    job = _job(task) or {}
    expect(cp.returncode == 0 and re.search(rf"STALE-JOB cleared pid={dead} case=C1 killed_case=none", cp.stdout)
           and "WAIT-DONE exit=0" in cp.stdout and job.get("pid") != dead and job.get("exit_code") == 0
           and _marker(task) is None,
           "stale: dead-pid job and marker cleared", f"(rc={cp.returncode}, out={cp.stdout!r}, job={job!r})")

    # a live worker whose heartbeat is 200 s old: JOB-HUNG, nothing cleared or killed, --detach refuses
    repo, task = _fixture([("C1", 30, 0, "smoke")])
    rc, wpid, _ = _start(repo, task, "run", "C1", env_extra={"LAIATH_VS_HEARTBEAT_S": "600"})
    ready = _wait_for(lambda: (_job(task) or {}).get("child") is not None and _marker(task) is not None, 30)
    job = _job(task) or {}
    job["heartbeat_at"] = _iso(200)
    _put(task / ".validation-job.json", job)
    before = (task / ".validation-job.json").read_bytes()
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=60)
    det = _vs(repo, "run", str(task), "C1", "--detach", "--max", "0", timeout=60)
    logs = list((task / "runs").glob("job-*.log"))
    expect(wpid > 0 and ready and cp.returncode == 10 and re.search(r"JOB-HUNG pid=\d+ case=C1 hb_age=\d+s", cp.stdout)
           and "JOB-LOST" not in cp.stdout and det.returncode == 6 and "JOB-HUNG" in det.stdout
           and "RUN-ACTIVE" in det.stdout and "JOB-STARTED" not in det.stdout
           and (task / ".validation-job.json").read_bytes() == before
           and _alive(wpid) and _marker(task) is not None and len(logs) == 1,
           "stale: alive worker with stale heartbeat JOB-HUNG nothing cleared",
           f"(wait rc={cp.returncode} out={cp.stdout!r}; detach rc={det.returncode} out={det.stdout!r}; logs={logs!r})")
    _stop_jobs()


def test_lost() -> None:
    """Pre-fix failure: JOB-LOST only cleared files (`killed_case=none` always), so the case tree, or the sync / probe /
    recover / exec child, of a dead worker kept running (plan section C1/C2, RT-33, RT-35)."""
    # dead worker, nothing recorded
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    _write_job(task, _dead_pid())
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=60)
    expect(cp.returncode == 10 and "JOB-LOST" in cp.stdout and "killed_case=none" in cp.stdout
           and _job(task) is None,
           "lost: dead worker JOB-LOST exit 10", f"(rc={cp.returncode}, out={cp.stdout!r})")

    # a live pid with another start time is not the worker (pid reuse)
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    _write_job(task, os.getpid(), pid_start="1")
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=60)
    expect(bool(_proc_start(os.getpid())) and cp.returncode == 10 and "JOB-LOST" in cp.stdout and _alive(os.getpid()),
           "lost: reused pid is not the worker", f"(rc={cp.returncode}, out={cp.stdout!r})")

    # the marker's case tree is killed by identity
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    out = repo / "tree.txt"
    root = _spawn_tree(repo, out)
    up = _wait_for(lambda: len(_pid_lines(out)) == 2, 30)
    pids = list(_pid_lines(out).values()) + [root.pid]
    dead = _dead_pid()
    _write_job(task, dead)
    _write_marker(task, dead, root.pid, _proc_start(root.pid))
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=60)
    gone = _wait_for(lambda: root.poll() is not None and not any(_alive(p) for p in pids if p != root.pid), 10)
    expect(up and cp.returncode == 10 and f"killed_case={root.pid}" in cp.stdout and gone
           and _marker(task) is None and _job(task) is None,
           "lost: recorded case tree killed",
           f"(rc={cp.returncode}, out={cp.stdout!r}, alive={[p for p in pids if _alive(p)]!r})")

    # a recorded start time that does not match is never killed
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    out = repo / "tree.txt"
    root = _spawn_tree(repo, out)
    up = _wait_for(lambda: len(_pid_lines(out)) == 2, 30)
    dead = _dead_pid()
    _write_job(task, dead)
    _write_marker(task, dead, root.pid, "12345")
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=60)
    expect(up and cp.returncode == 10 and "killed_case=none" in cp.stdout and root.poll() is None,
           "lost: pid with another start time not killed", f"(rc={cp.returncode}, out={cp.stdout!r})")
    _kill_tree(root.pid)

    if not sys.platform.startswith("linux"):
        print("SKIP lost: group rows need linux")
        return

    # Linux: the recorded setsid fake-ssh group (no leader here, so PDEATHSIG cannot help)
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    (repo / "fakessh.py").write_text(_FAKE_SSH, encoding="utf-8")
    pgf = repo / "pgid.txt"
    ssh = subprocess.Popen([PY, "fakessh.py", "pgid.txt"], cwd=repo, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    _ROOTS.append(ssh.pid)
    _PGIDS.append(ssh.pid)
    up = _wait_for(lambda: pgf.exists() and pgf.read_text().strip().isdigit(), 30)
    dead = _dead_pid()
    _write_job(task, dead)
    _write_marker(task, dead, ssh.pid, _proc_start(ssh.pid))
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=60)
    reaped = _wait_for(lambda: ssh.poll() is not None, 10)
    try:
        os.killpg(ssh.pid, 0)
        group_gone = False
    except ProcessLookupError:
        group_gone = True
    expect(up and cp.returncode == 10 and f"killed_case={ssh.pid}" in cp.stdout and reaped and group_gone,
           "lost: recorded case group killed", f"(rc={cp.returncode}, out={cp.stdout!r})")

    # Linux: a real job whose LAIATH_GPU_SYNC child group (phase sync) outlives the SIGKILLed worker
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    (repo / "fakessh.py").write_text(_FAKE_SSH, encoding="utf-8")
    pgf = repo / "pgid.txt"
    py = Path(PY).as_posix()
    rc, wpid, _ = _start(repo, task, "probe", env_extra={
        "LAIATH_GPU_EXEC": "local", "LAIATH_GPU_SYNC": f"'{py}' fakessh.py pgid.txt"})
    up = _wait_for(lambda: pgf.exists() and pgf.read_text().strip().isdigit()
                   and ((_job(task) or {}).get("child") or {}).get("phase") == "sync", 30)
    pgid = int(pgf.read_text().strip()) if pgf.exists() and pgf.read_text().strip().isdigit() else 0
    _PGIDS.append(pgid)
    child = (_job(task) or {}).get("child") or {}
    os.kill(wpid, signal.SIGKILL)  # no handler runs: only the recorded `child` leads the next wait to the group
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=60)
    gone = _wait_for(lambda: not _group_alive(pgid), 10)
    expect(wpid > 0 and up and child.get("pid") == pgid and cp.returncode == 10 and f"killed_case={pgid}" in cp.stdout
           and gone, "lost: sync-phase child group killed", f"(child={child!r}, rc={cp.returncode}, out={cp.stdout!r})")


# =============================================================================
# reattach
# =============================================================================

def test_reattach() -> None:
    """Pre-fix failure: no `wait`; with a launcher-owned worker, killing the observer would end the job
    and no fresh observer could pick it up (plan section G, TL-9)."""
    repo, task = _fixture([("C1", 6, 0, "smoke")])
    observer = subprocess.Popen(
        [PY, str(SCRIPT), "run", str(task), "C1", "--detach", "--max", "60"], cwd=repo,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=_env(),
    )
    _wait_for(lambda: _job(task) is not None, 30)
    wpid = int((_job(task) or {}).get("pid", 0))
    time.sleep(1)
    _kill_tree(observer.pid)
    observer.wait(timeout=30)
    cp = _vs(repo, "wait", str(task), "--max", "60", timeout=90)
    expect(wpid > 0 and cp.returncode == 0 and "WAIT-DONE exit=0" in cp.stdout and "C1 PASS" in cp.stdout
           and "JOB-LOST" not in cp.stdout,
           "reattach: new observer gets WAIT-DONE", f"(rc={cp.returncode}, out={cp.stdout!r})")
    again = _vs(repo, "wait", str(task), "--max", "5", timeout=30)
    expect(again.returncode == 0 and "WAIT-DONE exit=0" in again.stdout,
           f"reattach: a finished job re-prints WAIT-DONE (rc={again.returncode}, out={again.stdout!r})")


# =============================================================================
# killtree
# =============================================================================

_PARENT = (
    "import subprocess, sys\n"
    "sys.exit(subprocess.run([sys.executable, sys.argv[1], 'run', sys.argv[2], 'C1', '--detach', '--max', '30']).returncode)\n"
)


def _start_observer_tree(repo: Path, task: Path, **popen_kw) -> subprocess.Popen:
    (repo / "parent.py").write_text(_PARENT, encoding="utf-8")
    parent = subprocess.Popen(
        [PY, str(repo / "parent.py"), str(SCRIPT), str(task)], cwd=repo,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=_env(), **popen_kw,
    )
    _wait_for(lambda: _job(task) is not None, 30)
    time.sleep(2)
    return parent


def test_killtree_win() -> None:
    """Pre-fix failure: no detach, so `taskkill /T /F` of the launcher also killed the sweep (TL-2/TL-5)."""
    if sys.platform != "win32":
        print("SKIP killtree-win: not win32")
        return
    repo, task = _fixture([("C1", 8, 0, "smoke")])
    parent = _start_observer_tree(repo, task, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    wpid = int((_job(task) or {}).get("pid", 0))
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(parent.pid)], capture_output=True)
    parent.wait(timeout=30)
    alive = _alive(wpid)
    done = _wait_for(lambda: (_job(task) or {}).get("exit_code") == 0, 60)
    expect(wpid > 0 and alive and done, "killtree-win: observer tree killed, worker finished")


def test_killtree_posix() -> None:
    """Pre-fix failure: no detach, so SIGKILL of the observer session (or a ppid-walk kill) also killed
    the sweep (TL-5)."""
    if not sys.platform.startswith("linux"):
        print("SKIP killtree-posix: not linux")
        return
    repo, task = _fixture([("C1", 8, 0, "smoke")])
    parent = _start_observer_tree(repo, task, start_new_session=True)
    wpid = int((_job(task) or {}).get("pid", 0))
    found = _descendants(parent.pid)
    expect(wpid > 0 and found and wpid not in found,
           "killtree-posix: ppid-walk kill missed worker", f"(walk={found}, worker={wpid})")
    for p in found + [parent.pid]:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    try:
        os.killpg(parent.pid, signal.SIGKILL)
    except OSError:
        pass
    parent.wait(timeout=30)
    alive = _alive(wpid)
    done = _wait_for(lambda: (_job(task) or {}).get("exit_code") == 0, 60)
    expect(alive and done, "killtree-posix: observer session killed, worker finished")


# =============================================================================
# leader (plan section C3): a kill of the worker ends the case group
# =============================================================================

_TREE = (
    "import os, subprocess, sys, time\n"
    "out, delay = sys.argv[1], float(sys.argv[2])\n"
    "time.sleep(delay)\n"
    "subprocess.Popen([sys.executable, 'kid.py', out])\n"
    "with open(out, 'a') as f:\n"
    "    f.write('tree %d\\n' % os.getpid())\n"
    "time.sleep(120)\n"
)
_KID = (
    "import os, sys, time\n"
    "with open(sys.argv[1], 'a') as f:\n"
    "    f.write('kid %d\\n' % os.getpid())\n"
    "time.sleep(120)\n"
)
# fake ssh: record the process-group id, then exec a sleeper (the group the watcher / cleanup must end)
_FAKE_SSH = (
    "import os, sys\n"
    "with open(sys.argv[1], 'w') as f:\n"
    "    f.write(str(os.getpgrp()))\n"
    "os.execvp('sleep', ['sleep', '120'])\n"
)


def _case_fixture(files: dict[str, str], cmd_tail: str) -> tuple[Path, Path]:
    """Fixture whose only case C1 runs `python <cmd_tail>` instead of fx.py."""
    repo, task = _fixture([("C1", 0, 0, "smoke")])
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    ts = task / "validation-testset.yaml"
    ts.write_text(ts.read_text(encoding="utf-8").replace("fx.py 0 0", cmd_tail), encoding="utf-8")
    return repo, task


def _marker(task: Path) -> dict | None:
    try:
        return json.loads((task / ".validation-running.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pid_lines(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                out[parts[0]] = int(parts[1])
    except OSError:
        pass
    return out


def test_leader_win() -> None:
    """Pre-fix failure: the case bash was a plain child, so killing the worker left the case tree running
    (plan section C3, TL-6)."""
    if sys.platform != "win32":
        print("SKIP leader-win: not win32")
        return
    for label, delay in (("worker killed, case tree gone", "2"), ("immediate grandchild gone", "0")):
        repo, task = _case_fixture({"tree.py": _TREE, "kid.py": _KID}, f"tree.py tree.txt {delay}")
        out = repo / "tree.txt"
        rc, wpid, _ = _start(repo, task, "run", "C1")
        up = _wait_for(lambda: len(_pid_lines(out)) == 2, 30)
        marker = _marker(task) or {}
        bash_pid = int(marker.get("child_pid") or 0)
        pids = list(_pid_lines(out).values()) + [bash_pid]
        if label.startswith("worker"):
            expect(wpid > 0 and up and bash_pid > 0 and marker.get("child_start") and _alive(bash_pid),
                   "leader-win: marker records the case process", f"(marker={marker!r}, pids={pids!r})")
        subprocess.run(["taskkill", "/F", "/PID", str(wpid)], capture_output=True)  # the worker only: no /T
        gone = _wait_for(lambda: not any(_alive(p) for p in pids if p), 10)
        if not gone:
            for p in pids:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p)], capture_output=True)
        expect(wpid > 0 and up and gone, f"leader-win: {label}", f"(alive={[p for p in pids if _alive(p)]!r})")


def _group_alive(pgid: int) -> bool:
    """Any non-zombie process in process group `pgid` (Linux /proc)."""
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if fields[0] != "Z" and fields[2] == str(pgid):
                return True
    return False


def _leader_posix_case() -> tuple[Path, Path, int, int, dict]:
    """Start the fake-ssh case detached; -> (repo, task, worker pid, fake-ssh pgid, marker)."""
    repo, task = _case_fixture({"fakessh.py": _FAKE_SSH}, "fakessh.py pgid.txt")
    rc, wpid, _ = _start(repo, task, "run", "C1")
    pgf = repo / "pgid.txt"
    _wait_for(lambda: pgf.exists() and pgf.read_text().strip().isdigit()
              and bool((_marker(task) or {}).get("child_pid")), 30)
    pgid = int(pgf.read_text().strip()) if pgf.exists() and pgf.read_text().strip().isdigit() else 0
    _PGIDS.append(pgid)
    return repo, task, wpid, pgid, _marker(task) or {}


def test_leader_posix() -> None:
    """Pre-fix failure: the case bash was a plain child of the worker; TERM/HUP/KILL of the worker left it (and
    its ssh client) running, so the remote watcher never fired (plan section C3, D12/D16)."""
    if not sys.platform.startswith("linux"):
        print("SKIP leader-posix: not linux")
        return
    for sig, code, msg in (
        (signal.SIGTERM, 143, "leader-posix: TERM worker -> case group gone, marker removed"),
        (signal.SIGHUP, 129, "leader-posix: HUP worker -> case group gone"),
    ):
        repo, task, wpid, pgid, marker = _leader_posix_case()
        started = wpid > 0 and pgid > 0 and marker.get("child_pid") == pgid and bool(marker.get("child_start"))
        os.kill(wpid, sig)
        gone = _wait_for(lambda: not _group_alive(pgid), 10)
        done = _wait_for(lambda: (_job(task) or {}).get("exit_code") == code and _marker(task) is None, 10)
        expect(started and gone and done, msg,
               f"(started={started}, gone={gone}, job={_job(task)!r}, marker={_marker(task)!r})")

    repo, task, wpid, pgid, marker = _leader_posix_case()
    started = wpid > 0 and pgid > 0 and marker.get("child_pid") == pgid
    os.kill(wpid, signal.SIGKILL)  # no handler runs: only PR_SET_PDEATHSIG of the leader can end the group
    gone = _wait_for(lambda: not _group_alive(pgid), 10)
    expect(started and gone, "leader-posix: KILL worker -> case group gone",
           f"(started={started}, marker={marker!r}, alive={_group_alive(pgid)})")
    cp = _vs(repo, "wait", str(task), "--max", "5", timeout=30)
    expect(cp.returncode == 10 and "JOB-LOST" in cp.stdout and _marker(task) is None and _job(task) is None,
           "leader-posix: next wait clears marker", f"(rc={cp.returncode}, out={cp.stdout!r})")


_SUITES = {
    "detach": test_detach,
    "wait": test_wait,
    "active": test_active,
    "stale": test_stale,
    "lost": test_lost,
    "reattach": test_reattach,
    "killtree-win": test_killtree_win,
    "killtree-posix": test_killtree_posix,
    "leader-win": test_leader_win,
    "leader-posix": test_leader_posix,
}


def main() -> None:
    suites = [a for a in sys.argv[1:] if not a.startswith("-")] or list(_SUITES)
    unknown = [n for n in suites if n not in _SUITES]
    if unknown:
        print(f"UNKNOWN SUITES: {' '.join(unknown)}")
        sys.exit(2)
    for name in suites:
        _SUITES[name]()
        _stop_jobs()
    print(f"ALL SUITES OK: {' '.join(suites)}")


if __name__ == "__main__":
    main()
