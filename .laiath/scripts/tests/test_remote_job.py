# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for remote_job.py. The remote script text runs in local bash with stub systemd-run / loginctl / tmux /
setsid on PATH; `run` is a local `bash -c`. No real sleep over 3 s: poll's sleep is injected and bounded."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import remote_job  # noqa: E402
import laiath_tmp  # noqa: E402

CWD = REPO_ROOT.as_posix()

STUBS = {
    "systemd-run": r'''#!/bin/bash
echo "systemd-run $*" >> "$STUB_LOG"
[ "${STUB_SYSTEMD_OK:-1}" = 1 ] || exit 1
while [ $# -gt 0 ]; do
  case "$1" in --user|--collect|--quiet|--unit=*|--setenv=*) shift;; *) break;; esac
done
[ $# -gt 0 ] || exit 0
[ "$1" = true ] && exit 0
( env -i PATH="$PATH" HOME="$HOME" "$@" </dev/null >/dev/null 2>&1 & )
''',
    "loginctl": '#!/bin/bash\necho "loginctl $*" >> "$STUB_LOG"\necho "${STUB_LINGER:-no}"\n',
    "tmux": r'''#!/bin/bash
echo "tmux $*" >> "$STUB_LOG"
[ "${STUB_TMUX_OK:-0}" = 1 ] || exit 1
[ "$1" = "-V" ] && exit 0
cmd="${@: -1}"
( eval "$cmd" </dev/null >/dev/null 2>&1 & )
''',
    "setsid": '#!/bin/bash\nexec "$@"\n',
}


def _bash():
    b = shutil.which("bash")
    if not b:
        return None
    tools = "mktemp base64 cut tr wc tail head mv kill sleep"
    p = subprocess.run([b, "-c", "command -v " + tools], capture_output=True)
    return b if p.returncode == 0 and len(p.stdout.split()) == len(tools.split()) else None


class Box:
    def __init__(self, base: Path):
        self.base = base
        self.root = base / "jobs"
        self.stubs = base / "stubs"
        self.stubs.mkdir()
        for name, text in STUBS.items():
            p = self.stubs / name
            with open(p, "w", newline="\n") as f:
                f.write(text)
            p.chmod(0o755)
        self.log = base / "stub.log"
        self.env = dict(os.environ)
        self.env["PATH"] = str(self.stubs) + os.pathsep + self.env.get("PATH", "")
        self.env["LAIATH_REMOTE_JOB_ROOT"] = self.root.as_posix()
        self.env["STUB_LOG"] = self.log.as_posix()
        self.live = []

    def run(self, line):
        r = subprocess.run(["bash", "-c", line], capture_output=True, text=True, env=self.env, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def stub_log(self):
        return self.log.read_text() if self.log.exists() else ""

    def kill(self, job_id):
        d = (self.root / job_id).as_posix()
        self.run(remote_job.KILL_FRAGMENT + 'laiath_kill_job "%s" "%s"' % (d, job_id))

    def start(self, job_id, cmd, **kw):
        r = remote_job.start(self.run, job_id, cmd, CWD, **kw)
        self.live.append(job_id)
        return r

    def poll(self, job_id, chunks=None):
        calls = []

        def sl(s):
            calls.append(s)
            assert len(calls) < 300, "poll did not finish"
            time.sleep(0.05)
        out = chunks if chunks is not None else []
        return remote_job.poll(self.run, job_id, out.append, interval_s=0.05, sleep=sl)


@pytest.fixture
def box():
    if _bash() is None:
        pytest.skip("bash with base64/cut/tr/wc/tail/head/mv not available")
    base = Path(laiath_tmp.mkdtemp("rjob-"))
    b = Box(base)
    yield b
    for j in b.live:
        b.kill(j)
    shutil.rmtree(base, ignore_errors=True)


def test_backend_selection_systemd_tmux_nohup(box):
    box.env.update({"STUB_LINGER": "yes", "STUB_SYSTEMD_OK": "1", "STUB_TMUX_OK": "1"})
    a = box.start("sel-systemd", "echo hi")
    assert a["state"] == "started" and a["backend"] == "systemd"
    assert "--unit=laiath-job-sel-systemd" in box.stub_log()
    assert box.poll("sel-systemd")["state"] == "done"

    box.env["STUB_LINGER"] = "no"
    b = box.start("sel-tmux", "echo hi")
    assert b["backend"] == "tmux"
    assert "new-session -d -s laiath-job-sel-tmux" in box.stub_log()
    assert box.poll("sel-tmux")["state"] == "done"

    box.env["STUB_TMUX_OK"] = "0"
    c = box.start("sel-nohup", "echo hi")
    assert c["backend"] == "nohup"
    assert (box.root / "sel-nohup" / "backend").read_text() == "nohup"
    assert box.poll("sel-nohup")["state"] == "done"

    box.env["LAIATH_REMOTE_JOB_BACKEND"] = "nohup"
    box.env["STUB_LINGER"] = "yes"
    d = box.start("sel-env", "echo hi")
    assert d["backend"] == "nohup"
    box.poll("sel-env")
    box.env["STUB_TMUX_OK"] = "1"  # the explicit backend arg beats the env var; tmux must be startable for that
    e = box.start("sel-arg", "echo hi", backend="tmux")
    assert e["backend"] == "tmux"
    box.poll("sel-arg")


def test_auto_backend_skips_loginctl_without_user_manager(box):
    # V12: loginctl blocks ~25 s on a box with no running logind; it must not run when systemd-run --user fails.
    box.env.update({"STUB_LINGER": "yes", "STUB_SYSTEMD_OK": "0", "STUB_TMUX_OK": "0"})
    a = box.start("sel-nologind", "echo hi")
    assert a["state"] == "started" and a["backend"] == "nohup"
    assert "loginctl" not in box.stub_log()
    assert box.poll("sel-nologind")["state"] == "done"


def test_result_file_and_poll_done(box):
    s = box.start("res1", "echo out1; echo err1 >&2; exit 3", backend="nohup")
    assert s["state"] == "started"
    chunks = []
    r = box.poll("res1", chunks)
    assert r["state"] == "done" and r["rc"] == 3
    text = "".join(chunks)
    assert "out1" in text and "err1" in text
    d = box.root / "res1"
    assert not (d / "result").exists() and (d / "result.consumed").exists()
    assert r["log"].endswith("/log") or r["log"].endswith("\\log")
    assert box.poll("res1")["reason"] == "job-lost"  # consumed and gone: a second poll finds no result
    st = remote_job.status(box.run, "res1")
    assert st["state"] == "consumed" and st["rc"] == 3


def test_attach_if_running(box):
    a = box.start("att1", "sleep 15", backend="nohup")
    assert a["state"] == "started"
    pid = (box.root / "att1" / "pid").read_text().strip()
    b = box.start("att1", "sleep 15", backend="nohup")
    assert b["state"] == "attached"
    assert (box.root / "att1" / "pid").read_text().strip() == pid
    assert not list(box.root.glob("att1.prev-*"))
    assert remote_job.status(box.run, "att1")["state"] == "running"


def test_poll_ssh255_gives_up_infra_interrupted(monkeypatch, capsys):
    monkeypatch.delenv("LAIATH_REMOTE_JOB_SSH_FAILS", raising=False)
    sleeps = []
    calls = []

    def run(line):
        calls.append(line)
        return 255, "ssh: connect to host x port 22: Connection timed out"
    r = remote_job.poll(run, "job-255", lambda t: None, sleep=sleeps.append)
    assert r["state"] == "infra-interrupted" and r["reason"] == "ssh-255x6"
    assert len(calls) == 6 and sleeps == [10, 20, 40, 80, 120]
    assert "REMOTE-JOB infra-interrupted id=job-255 reason=ssh-255x6 last_rc=255" in capsys.readouterr().out


def test_moment_line_format(monkeypatch, capsys):
    monkeypatch.setenv("LAIATH_REMOTE_JOB_SSH_FAILS", "2")
    r = remote_job.poll(lambda line: (255, "boom\nline2"), "abc", lambda t: None, sleep=lambda s: None)
    assert r["reason"] == "ssh-255x2"
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert re.fullmatch(r"REMOTE-JOB infra-interrupted id=abc reason=ssh-255x2 last_rc=255 last_out=boom line2", out[0])


def test_poll_job_lost(box):
    box.start("lost1", "echo x", backend="nohup")
    assert box.poll("lost1")["state"] == "done"
    r = box.poll("lost1")  # result consumed, pid dead
    assert r["state"] == "infra-interrupted" and r["reason"] == "job-lost" and r["rc"] is None


def test_bad_job_id_rejected(box):
    for bad in ("a b", "../x", "", "..", "x;y", "a/b"):
        with pytest.raises(ValueError):
            remote_job.start(box.run, bad, "echo", CWD)
        with pytest.raises(ValueError):
            remote_job.poll(box.run, bad, None)
        with pytest.raises(ValueError):
            remote_job.status(box.run, bad)
    assert not box.root.exists() or not list(box.root.iterdir())


def test_start_fresh_after_consumed_result(box):
    box.start("fresh1", "echo one", backend="nohup")
    ch1 = []
    assert box.poll("fresh1", ch1)["state"] == "done"
    s = box.start("fresh1", "echo one", backend="nohup")
    assert s["state"] == "started"
    assert len(list(box.root.glob("fresh1.prev-*"))) == 1
    ch2 = []
    assert box.poll("fresh1", ch2)["state"] == "done"
    assert "one" in "".join(ch2)  # fresh log read from offset 0
    # unconsumed result -> finished, nothing launched, next poll returns it
    box.start("fresh1", "echo one", backend="nohup")
    for _ in range(100):
        if (box.root / "fresh1" / "result").exists():
            break
        time.sleep(0.05)
    f = box.start("fresh1", "echo one", backend="nohup")
    assert f["state"] == "finished"
    r = box.poll("fresh1")
    assert r["state"] == "done" and r["rc"] == 0


def test_start_with_other_cmd_same_id_starts_fresh(box, capsys):
    a = box.start("sup1", "sleep 15", backend="nohup")
    assert a["state"] == "started" and not a["superseded"]
    old_pid = (box.root / "sup1" / "pid").read_text().strip()
    assert box.start("sup1", "sleep 15", backend="nohup")["state"] == "attached"
    capsys.readouterr()
    b = box.start("sup1", "echo B; exit 7", backend="nohup")
    assert b["state"] == "started" and b["superseded"] is True
    out = capsys.readouterr().out
    assert out.index("REMOTE-JOB superseded id=sup1") < out.index("REMOTE-JOB started id=sup1")
    assert re.search(r"old_key=[0-9a-f]{12} new_key=[0-9a-f]{12}", out)
    assert box.run("kill -0 %s" % old_pid)[0] != 0
    assert len(list(box.root.glob("sup1.prev-*"))) == 1
    ch = []
    r = box.poll("sup1", ch)
    assert r["rc"] == 7 and "B" in "".join(ch)


def test_job_env_file_non_login(box):
    box.env["STUB_LINGER"] = "yes"
    shell = "export LAIATH_T_FOO=bar-1; "
    run = lambda line: box.run(shell + line)  # noqa: E731
    remote_job.start(run, "env1", 'echo FOO=$LAIATH_T_FOO; shopt -q login_shell && echo login || echo nologin',
                     CWD, backend="systemd")
    box.live.append("env1")
    assert "systemd-run" in box.stub_log()
    ch = []
    r = box.poll("env1", ch)
    text = "".join(ch)
    assert r["rc"] == 0 and "FOO=bar-1" in text and "nologin" in text
    remote_job.start(run, "env2", 'shopt -q login_shell && echo login || echo nologin', CWD,
                     backend="nohup", login=True)
    box.live.append("env2")
    ch2 = []
    box.poll("env2", ch2)
    assert re.search(r"^login$", "".join(ch2), re.M)
    assert "bash -l" in (box.root / "env2" / "run.sh").read_text()


# ---- WP3b: CLI (run / start / poll / status / stop) and the deadline stop -------------------------------------

def _wrapper(box):
    p = box.base / "fakewrap.sh"
    with open(p, "w", newline="\n") as f:
        f.write('#!/bin/bash\neval "$1"\n')
    return "bash " + p.as_posix()


def _cli(box, sub, job_id, *rest, cmd=None, wrapper=None, timeout=60, extra_env=None):
    env = dict(box.env)
    env.update(extra_env or {})
    env["LAIATH_REMOTE_JOB_BACKEND"] = "nohup"
    argv = [sys.executable, str(SCRIPTS / "remote_job.py"), sub, "--exec", wrapper or _wrapper(box),
            "--id", job_id, "--interval-s", "0.2", *rest]
    if cmd is not None:
        argv += ["--", *cmd]
    box.live.append(job_id)
    return subprocess.run(argv, capture_output=True, text=True, env=env, timeout=timeout)


def _body_pid_kill(box, workdir):
    f = workdir / "body.pid"
    if f.exists():
        box.run("kill -KILL %s 2>/dev/null; true" % f.read_text().strip())


def test_run_subcommand_attach_and_deadline_stop(box):
    work = box.base / "work"
    work.mkdir()
    try:
        # streams the log and exits with the job rc
        r = _cli(box, "run", "cli-rc", "--cwd", CWD, cmd=["echo streamed-line; exit 5"])
        assert r.returncode == 5, r.stdout + r.stderr
        assert "streamed-line" in r.stdout and "REMOTE-JOB done id=cli-rc rc=5" in r.stdout

        # a run while the same job (same cwd + cmd) is still running attaches
        body = "sleep 1; echo late-line; exit 4"
        remote_job.start(box.run, "cli-att", body, CWD, backend="nohup")
        box.live.append("cli-att")
        r = _cli(box, "run", "cli-att", "--cwd", CWD, cmd=[body])
        assert r.returncode == 4, r.stdout + r.stderr
        assert "REMOTE-JOB attached id=cli-att" in r.stdout and "late-line" in r.stdout

        # deadline: stop kills the job, exit 124, moment line, result.consumed
        t0 = time.monotonic()
        r = _cli(box, "run", "cli-dl", "--cwd", work.as_posix(), "--deadline-s", "2",
                 cmd=["echo $$ > body.pid; exec sleep 30"])
        assert time.monotonic() - t0 < 10
        assert r.returncode == 124, r.stdout + r.stderr
        assert re.search(r"^REMOTE-JOB deadline id=cli-dl deadline_s=2 elapsed_s=\d+\.\d backend=nohup last_log=",
                         r.stdout, re.M), r.stdout
        d = box.root / "cli-dl"
        consumed = (d / "result.consumed").read_text()
        assert "rc=124" in consumed and "reason=deadline" in consumed and "end=" in consumed
        assert not (d / "result").exists()
        assert box.run("kill -0 %s" % (d / "pid").read_text().strip())[0] != 0

        # two args after -- exit 2
        r = _cli(box, "run", "cli-two", "--cwd", CWD, cmd=["echo a", "echo b"])
        assert r.returncode == 2 and "remote_job: one command string after --" in r.stderr
        r = _cli(box, "start", "cli-two", "--cwd", CWD, cmd=["echo a", "echo b"])
        assert r.returncode == 2

        # poll give-up: INFRA last line, exit 255
        r = _cli(box, "poll", "cli-255", wrapper="exit 255 #", extra_env={"LAIATH_REMOTE_JOB_SSH_FAILS": "1"})
        assert r.returncode == 255, r.stdout + r.stderr
        assert r.stdout.strip().splitlines()[-1] == "INFRA infra-interrupted ssh-255x1"
    finally:
        _body_pid_kill(box, work)


def test_rerun_after_deadline_executes_again(box):
    work = box.base / "work2"
    work.mkdir()
    body = "echo $$ > body.pid; if [ -e marker ]; then echo again; exit 9; else touch marker; exec sleep 30; fi"
    try:
        r = _cli(box, "run", "rr1", "--cwd", work.as_posix(), "--deadline-s", "2", cmd=[body])
        assert r.returncode == 124, r.stdout + r.stderr
        _body_pid_kill(box, work)
        r = _cli(box, "run", "rr1", "--cwd", work.as_posix(), "--deadline-s", "20", cmd=[body])
        assert r.returncode == 9, r.stdout + r.stderr
        assert "again" in r.stdout
    finally:
        _body_pid_kill(box, work)


def test_cli_run_without_cwd_runs_in_remote_home(box):
    # V12 cli-run-one-arg: no --cwd must not send this host's cwd to the box; the job starts in the box's $HOME.
    home = box.base / "home"
    home.mkdir()
    body = '[ "$(pwd -P)" = "$(cd "$HOME" && pwd -P)" ] && echo in-home || { echo "not-home $(pwd)"; exit 7; }'
    r = _cli(box, "run", "cli-nocwd", cmd=[body], extra_env={"HOME": home.as_posix()})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "in-home" in r.stdout and "cd failed" not in r.stdout
    # a no-cwd job ($HOME) and a job in a literal "~" dir must not share a key
    assert remote_job.default_key(None, "x") != remote_job.default_key("~", "x")


def test_run_sh_syntax_any_cwd(tmp_path):
    for i, cwd in enumerate(["/a b/c\\", 'a"b$c`d\\', "it's\nnl", None]):
        text = remote_job._run_sh(cwd, False)
        if cwd is None:
            assert 'cd "$HOME" 2>/dev/null' in text
        p = tmp_path / ("run%d.sh" % i)
        with open(p, "w", newline="\n") as f:
            f.write(text)
        r = subprocess.run(["bash", "-n", p.as_posix()], capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, (cwd, r.stderr)


def test_call_timeout_kills_tree(capsys):
    if _bash() is None:
        pytest.skip("bash not available")
    base = Path(laiath_tmp.mkdtemp("rjto-"))
    try:
        mark = (base / "late").as_posix()
        run = remote_job.run_from_wrapper("bash -c", timeout_s=2)
        t0 = time.monotonic()
        rc, out = run("sleep 4; touch %s; echo late" % mark)
        took = time.monotonic() - t0
        assert (rc, out) == (255, "")
        assert took < 5, took  # a 2 s bound returns in about 2 s, not the grandchild's lifetime
        assert "REMOTE-JOB call-timeout timeout_s=2 cmd=sleep 4" in capsys.readouterr().out
        time.sleep(3)  # past the sleep: a surviving tree would have touched the marker
        assert not (base / "late").exists()
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_reused_pid_not_attached(box):
    rc, out = box.run("nohup sleep 60 >/dev/null 2>&1 & echo $!")
    pid = out.strip().splitlines()[-1]
    try:
        key = remote_job.default_key(CWD, "echo hi")
        for jid in ("reuse1", "reuse2"):
            d = box.root / jid
            d.mkdir(parents=True)
            (d / "key").write_text(key)
            (d / "pid").write_text(pid)
        s = box.start("reuse1", "echo hi", backend="nohup")
        assert s["state"] == "started"
        assert len(list(box.root.glob("reuse1.prev-*"))) == 1
        assert box.poll("reuse1")["state"] == "done"
        r = box.poll("reuse2")
        assert r["state"] == "infra-interrupted" and r["reason"] == "job-lost"
        assert remote_job.status(box.run, "reuse2")["alive"] is False
    finally:
        box.run("kill -KILL %s 2>/dev/null; true" % pid)


def test_move_aside_failure_refuses(box):
    d = box.root / "mv1"
    d.mkdir(parents=True)
    (d / "key").write_text(remote_job.default_key(CWD, "echo hi"))
    (d / "pid").write_text("999999")
    stub = box.stubs / "mv"
    with open(stub, "w", newline="\n") as f:
        f.write("#!/bin/bash\nexit 1\n")
    stub.chmod(0o755)
    try:
        with pytest.raises(RuntimeError):
            remote_job.start(box.run, "mv1", "echo hi", CWD, backend="nohup")
        rc, out = box.run(remote_job.start_script("mv1", "echo hi", CWD, "nohup"))
        assert rc == 1 and "REMOTE-JOB start-failed id=mv1 backend=none reason=move-aside" in out
        assert "REMOTE-JOB started" not in out
        assert d.exists() and not list(box.root.glob("mv1.prev-*"))
    finally:
        stub.unlink()


def test_cli_start_failed_is_infra(box):
    wrapper = "echo 'REMOTE-JOB start-failed id=sf1 backend=nohup'; exit 1 #"
    for sub in ("run", "start"):
        r = _cli(box, sub, "sf1", cmd=["echo hi"], wrapper=wrapper)
        assert r.returncode == 255, r.stdout + r.stderr
        assert r.stdout.strip().splitlines()[-1] == "INFRA infra-interrupted start-failed"
        assert "Traceback" not in r.stderr


def test_attach_deadline_counts_from_job_start(box):
    box.start("att-dl", "sleep 30", backend="nohup")
    started = box.root / "att-dl" / "started"
    for _ in range(100):
        if started.exists() and started.read_text().strip():
            break
        time.sleep(0.05)
    started.write_text("%d\n" % (int(time.time()) - 10))
    t0 = time.monotonic()
    r = _cli(box, "run", "att-dl", "--cwd", CWD, "--deadline-s", "5", cmd=["sleep 30"])
    assert time.monotonic() - t0 < 25
    assert r.returncode == 124, r.stdout + r.stderr
    m = re.search(r"REMOTE-JOB attached id=att-dl backend=nohup elapsed=(\d+) dir=", r.stdout)
    assert m and int(m.group(1)) >= 10, r.stdout
    m = re.search(r"REMOTE-JOB deadline id=att-dl deadline_s=5 elapsed_s=(\d+)\.\d", r.stdout)
    assert m and int(m.group(1)) >= 10, r.stdout


def test_attach_elapsed_never_negative(box):
    box.start("att-neg", "sleep 30", backend="nohup")
    started = box.root / "att-neg" / "started"
    for _ in range(100):
        if started.exists() and started.read_text().strip():
            break
        time.sleep(0.05)
    for bad in ("%d\n" % (int(time.time()) + 100), "x\n"):
        started.write_text(bad)
        box.live.append("att-neg")
        rc, out = box.run(remote_job.start_script("att-neg", "sleep 30", CWD, "nohup"))
        assert rc == 0, out
        assert re.search(r"REMOTE-JOB attached id=att-neg backend=nohup elapsed=0 dir=", out), out
        assert remote_job.start(box.run, "att-neg", "sleep 30", CWD, backend="nohup")["state"] == "attached"
    for bad in ("-5\n", "1.7e9\n"):
        started.write_text(bad)
        rc, out = box.run(remote_job.start_script("att-neg", "sleep 30", CWD, "nohup"))
        assert rc == 0, out
        mt = re.search(r"REMOTE-JOB attached id=att-neg backend=nohup elapsed=(\d+) dir=", out)
        assert mt and int(mt.group(1)) < 5, out
    # leading zero is decimal (no octal parse error): attaches with a numeric elapsed
    started.write_text("0123\n")
    rc, out = box.run(remote_job.start_script("att-neg", "sleep 30", CWD, "nohup"))
    assert rc == 0, out
    assert re.search(r"REMOTE-JOB attached id=att-neg backend=nohup elapsed=\d+ dir=", out), out


def test_resume_failure_is_rc255(monkeypatch, capsys):
    if sys.platform != "win32":
        pytest.skip("win32 Job Object path")
    import ctypes
    real = ctypes.WinDLL

    class _Nt:
        def __init__(self, nt):
            self._nt = nt

        def __getattr__(self, name):
            if name == "NtResumeProcess":
                class _F:
                    argtypes = restype = None

                    def __call__(self, h):
                        return ctypes.c_long(0xC0000008 - (1 << 32)).value
                return _F()
            return getattr(self._nt, name)

    def fake_windll(name, *a, **kw):
        d = real(name, *a, **kw)
        return _Nt(d) if str(name).lower().startswith("ntdll") else d

    monkeypatch.setattr(ctypes, "WinDLL", fake_windll)
    t0 = time.monotonic()
    rc, out, err = remote_job._bounded_call(["bash", "-c", "sleep 20"], 20)
    assert (rc, out) == (255, "") and "resume-failed status=0xc0000008" in err
    assert time.monotonic() - t0 < 5
    assert "call-timeout" not in capsys.readouterr().out


def test_cli_start_poll_status(box):
    r = _cli(box, "start", "sps1", "--cwd", CWD, cmd=["echo hello-sps; exit 2"])
    assert r.returncode == 0 and "REMOTE-JOB started id=sps1" in r.stdout
    r = _cli(box, "poll", "sps1")
    assert r.returncode == 2 and "hello-sps" in r.stdout
    r = _cli(box, "status", "sps1")
    assert r.returncode == 0 and '"state": "consumed"' in r.stdout and '"rc": 2' in r.stdout
    # stop on a consumed job keeps its rc; stop on an unknown id is "none"
    r = _cli(box, "stop", "sps1")
    assert r.returncode == 2 and '"state": "done"' in r.stdout
    r = _cli(box, "stop", "sps-missing")
    assert r.returncode == 0 and '"state": "none"' in r.stdout


def test_stop_returns_result_written_before_kill(box):
    box.start("stp1", "echo quick; exit 6", backend="nohup")
    for _ in range(100):
        if (box.root / "stp1" / "result").exists():
            break
        time.sleep(0.05)
    s = remote_job.stop(box.run, "stp1")
    assert s == {"state": "done", "rc": 6}
    d = box.root / "stp1"
    assert not (d / "result").exists() and (d / "result.consumed").exists()


def test_deadline_moment_line_format(capsys):
    import subprocess as sp
    line = remote_job.deadline_line("jid", 2.0, 2.04, "nohup", "a\nb  c")
    assert re.fullmatch(r"REMOTE-JOB deadline id=jid deadline_s=2 elapsed_s=2\.0 backend=nohup last_log=a b c", line)
    cl = remote_job.call_timeout_line(20.0, "echo   " + "x" * 200)
    m = re.fullmatch(r"REMOTE-JOB call-timeout timeout_s=20 cmd=(.*)", cl)
    assert m and len(m.group(1)) == 80 and m.group(1).startswith("echo x")

    seen = {}

    def runner(argv, timeout=None):
        seen["timeout"] = timeout
        raise sp.TimeoutExpired(argv, timeout)
    run = remote_job.run_from_wrapper("somewrapper", runner=runner, timeout_s=3)
    assert run("echo hi") == (255, "")
    assert seen["timeout"] == 3
    assert "REMOTE-JOB call-timeout timeout_s=3 cmd=echo hi" in capsys.readouterr().out

    seen.clear()

    def ok_runner(argv, timeout=None):
        seen["timeout"] = timeout
        return 0, "o", "e"
    assert remote_job.run_from_wrapper("somewrapper", runner=ok_runner)("x") == (0, "oe")
    assert seen["timeout"] == 20.0


def test_cli_cwd_undoes_msys_path_conversion(monkeypatch):
    # 12-08 s2q V07b: the REMOTE-DETACH `bash -c` line made Git Bash hand `--cwd /home/user/laiath-s2q` to python as
    # `C:/Program Files/Git/home/user/laiath-s2q`; the box `cd` failed. main undoes it via remote_test.posix_workdir.
    import remote_test
    monkeypatch.setattr(remote_test, "_msys_root", lambda: "")
    monkeypatch.setenv("EXEPATH", "C:\\Program Files\\Git\\bin")
    seen = {}
    monkeypatch.setattr(remote_job, "_cmd_run", lambda args, run: seen.setdefault("cwd", args.cwd) and 0)
    for given, want in (("C:/Program Files/Git/home/user/laiath-s2q", "/home/user/laiath-s2q"),
                        ("/home/user/laiath-s2q", "/home/user/laiath-s2q"), ("D:/other/x", "D:/other/x")):
        seen.clear()
        remote_job.main(["run", "--exec", "w", "--id", "j1", "--cwd", given, "--", "true"])
        assert seen["cwd"] == want, (given, seen)
