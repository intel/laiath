# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`child_env` (FIX11a): credential-scrubbed child environment, pr-review tasks only.

Every spawn here is one bounded `_exec_logged` / `subprocess.run` call (timeout 60 s, one grandchild, no loops).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import child_env  # noqa: E402
import validation_status  # noqa: E402

REPO = SCRIPTS.parent.parent

FORBIDDEN = ["GH_TOKEN", "GITHUB_TOKEN", "GH_HOST", "GH_ENTERPRISE_TOKEN", "GIT_ASKPASS", "SSH_ASKPASS",
             "SSH_AUTH_SOCK", "SSH_AGENT_PID", "GCM_X", "CARGO_REGISTRY_TOKEN", "CARGO_REGISTRIES_X_TOKEN",
             "HF_TOKEN", "MY_SECRET", "VSCODE_GIT_IPC_HANDLE", "UNKNOWN_VAR"]
KEPT = ["PATH", "LAIATH_X", "CARGO_TARGET_DIR", "SYCL_CACHE_PERSISTENT", "GIT_CEILING_DIRECTORIES"]


def _task(tmp_path: Path, name: str, task_type: str | None) -> Path:
    d = tmp_path / name
    d.mkdir()
    if task_type is not None:
        (d / "task.json").write_text(json.dumps({"meta": {"task_type": task_type}}), encoding="utf-8")
    return d


def test_scrub_table(tmp_path):
    env = {n: "v-" + n for n in FORBIDDEN + KEPT}
    env["gh_token"] = "lower"  # lower-case names are compared upper-cased
    env["Path"] = env.pop("PATH")
    scratch = tmp_path / "s"
    out, dropped = child_env.scrub(env, scratch)
    up = {k.upper(): v for k, v in out.items()}
    for n in FORBIDDEN + ["gh_token"]:
        assert n.upper() not in up, n
        assert n in dropped, n
    assert dropped == sorted(dropped)
    for n in KEPT:
        assert n.upper() in up, n
    assert not [k for k in out if k.upper() in ("GH_TOKEN",)]
    for n in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        assert Path(up[n]).is_relative_to(scratch), n
    if os.name == "nt":
        for n in ("USERPROFILE", "APPDATA"):
            assert Path(up[n]).is_relative_to(scratch), n
    gc = Path(up["GIT_CONFIG_GLOBAL"])
    assert gc.is_file() and gc.read_text(encoding="utf-8") == ""
    assert up["GIT_CONFIG_NOSYSTEM"] == "1"
    assert up["GIT_CONFIG_COUNT"] == "1"
    assert up["GIT_CONFIG_KEY_0"] == "credential.helper"
    assert up["GIT_CONFIG_VALUE_0"] == ""
    gh = Path(up["GH_CONFIG_DIR"])
    assert gh.is_dir() and not list(gh.iterdir())
    assert up["NODEFAULTCURRENTDIRECTORYINEXEPATH"] == "1"
    home = Path.home()
    assert up["CARGO_HOME"] == str(home / ".cargo")
    assert up["RUSTUP_HOME"] == str(home / ".rustup")
    out2, _ = child_env.scrub({"CARGO_HOME": "/x/cargo", "RUSTUP_HOME": "/x/rustup"}, tmp_path / "s2")
    assert out2["CARGO_HOME"] == "/x/cargo" and out2["RUSTUP_HOME"] == "/x/rustup"
    # FIX22: userinfo in a kept variable's VALUE drops the name (never the value on the dropped list)
    out3, dropped3 = child_env.scrub(
        {"CARGO_HTTP_PROXY": "http://u:p@h:1", "CARGO_REGISTRIES_X_INDEX": "https://tok@github.com/x",
         "CARGO_HTTP_TIMEOUT": "30", "LAIATH_URL": "http://h:1/x"}, tmp_path / "s3")
    assert "CARGO_HTTP_PROXY" not in out3 and "CARGO_REGISTRIES_X_INDEX" not in out3
    assert "CARGO_HTTP_PROXY" in dropped3 and "CARGO_REGISTRIES_X_INDEX" in dropped3
    assert out3["CARGO_HTTP_TIMEOUT"] == "30" and out3["LAIATH_URL"] == "http://h:1/x"
    assert not any("u:p@" in d or "tok@" in d for d in dropped3)


def test_no_proxy_single_key(tmp_path):
    env = {"no_proxy": "proxy.example", "NO_PROXY": "x", "PATH": "p"}
    out, _ = child_env.scrub(env, tmp_path / "s")
    keys = [k for k in out if k.upper() == "NO_PROXY"]
    if os.name == "nt":
        assert keys == ["NO_PROXY"], keys
    else:
        assert "NO_PROXY" in keys
    assert out["NO_PROXY"] == "127.0.0.1,localhost,::1"
    assert "proxy.example" not in out.values() and "x" not in out.values()


def test_python_utf8_pinned(tmp_path):
    out, _ = child_env.scrub({"PATH": "p"}, tmp_path / "s")
    assert out["PYTHONUTF8"] == "1" and out["PYTHONIOENCODING"] == "utf-8"
    out2, _ = child_env.scrub({"PYTHONIOENCODING": "cp1252"}, tmp_path / "s2")
    assert out2["PYTHONIOENCODING"] == "cp1252" and out2["PYTHONUTF8"] == "1"


def test_non_pr_unchanged(tmp_path, capsys):
    env = {"GH_TOKEN": "leak-gh", "HOME": "/h", "PATH": "/p", "ODD": "1"}
    for name, tt in (("fe", "feature-enable"), ("me", "model-enable"), ("none", None)):
        assert child_env.for_task(_task(tmp_path, name, tt), env) == env
    assert child_env.for_task(tmp_path / "no-task-json", env) == env
    assert capsys.readouterr().out == ""
    out = child_env.for_task(_task(tmp_path, "pr", "pr-review"), env)
    assert "GH_TOKEN" not in out
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("CHILD-ENV scrub=pr-review")]
    assert len(lines) == 1
    assert "leak-gh" not in lines[0] and "/h " not in lines[0]
    assert "GH_TOKEN" in lines[0]


def test_for_task_registers_scratch_removal(tmp_path, monkeypatch, capsys):
    registered = []
    monkeypatch.setattr(child_env.atexit, "register", lambda fn, *args: registered.append((fn, args)))
    child_env.for_task(_task(tmp_path, "pr", "pr-review"), {"PATH": "/p"})
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("CHILD-ENV scrub=pr-review"))
    scratch = Path(line.split("home=", 1)[1]).parent
    assert scratch.is_dir()
    try:
        assert len(registered) == 1
        fn, args = registered[0]
        assert fn is child_env.shutil.rmtree and Path(args[0]) == scratch
        fn(*args)
        assert not scratch.exists()
    finally:
        child_env.shutil.rmtree(scratch, ignore_errors=True)


_CHILD = r"""
import os, subprocess, sys
for k in sorted(os.environ):
    print("ENVNAME", k)
print("HOME=" + os.environ.get("HOME", ""))
r = subprocess.run([sys.executable, "-c",
                    "import os\nfor k in sorted(os.environ): print('GRANDNAME', k)"],
                   capture_output=True, text=True, timeout=30)
print(r.stdout)
for k in ("GH_TOKEN", "GITHUB_TOKEN"):
    print("PROBE", k, k in os.environ)
"""

_LEAKS = {"GH_TOKEN": "leak-gh", "GITHUB_TOKEN": "leak-ghx", "GIT_ASKPASS": "leak-ask",
          "SSH_AUTH_SOCK": "leak-sock", "CARGO_REGISTRY_TOKEN": "leak-cargo"}


def _spawn(tmp_path, monkeypatch, task_type):
    for k, v in _LEAKS.items():
        monkeypatch.setenv(k, v)
    task = _task(tmp_path, "task", task_type)
    runs = tmp_path / "runs"
    runs.mkdir()
    log = tmp_path / "case.log"
    script = tmp_path / "child.py"
    script.write_text(_CHILD, encoding="utf-8")
    py = Path(sys.executable).as_posix()
    cmd = (f'"{py}" "{script.as_posix()}"; git config --get-all credential.helper; echo HELPER-RC=$?')
    cap, live, case_env = validation_status._make_watch(
        REPO, task, runs, "w", "C1", "tag-c1", log, "local", None, cmd)
    validation_status._exec_logged(cmd, log, REPO, 60.0, env=case_env)
    return log.read_text(encoding="utf-8", errors="replace")


def _names(text, tag):
    return {l.split(None, 1)[1].strip() for l in text.splitlines() if l.startswith(tag + " ")}


def test_vs_case_spawn(tmp_path, monkeypatch):
    text = _spawn(tmp_path, monkeypatch, "pr-review")
    assert "leak-" not in text
    for tag in ("ENVNAME", "GRANDNAME"):
        names = {n.upper() for n in _names(text, tag)}
        assert names, tag
        assert not names & {"GH_TOKEN", "GITHUB_TOKEN", "GIT_ASKPASS", "SSH_AUTH_SOCK", "CARGO_REGISTRY_TOKEN"}, tag
    home = [l for l in text.splitlines() if l.startswith("HOME=")][0][5:]
    assert "laiath-childenv-" in home
    # git prints one empty line and exits 0 for an empty-valued credential.helper (rc 1 if none): either way the
    # last non-blank line before HELPER-RC must be the child's own PROBE output, i.e. no helper value was listed
    head, _, rc = text.partition("HELPER-RC=")
    assert rc.strip()[:1] in ("0", "1"), text[-400:]
    before = [l for l in head.splitlines() if l.strip()]
    assert before[-1].startswith("PROBE "), before[-3:]


def test_cwd_exe_lookup_off(tmp_path):
    if os.name != "nt":
        print("SKIP cwd-exe-lookup: Windows-only (cmd.exe current-directory exe search)")
        return
    ws = tmp_path / "ws"
    (ws / "laiath").mkdir(parents=True)
    (ws / "laiath" / "cargo.bat").write_text("@echo HIJACKED\r\n", encoding="utf-8")
    bat = tmp_path / "run.bat"
    bat.write_text('@echo off\r\npushd "%~1\\laiath"\r\ncargo --version\r\n', encoding="utf-8")
    pr_dir = _task(tmp_path, "pr", "pr-review")
    e0 = {k: v for k, v in os.environ.items() if k.upper() != "NODEFAULTCURRENTDIRECTORYINEXEPATH"}

    def run(env):
        r = subprocess.run(["cmd", "/c", str(bat), str(ws)], env=env, capture_output=True, text=True, timeout=60)
        return r.stdout + r.stderr

    assert "HIJACKED" not in run(child_env.for_task(pr_dir, e0))
    assert "HIJACKED" in run(e0), "negative control: without the variable cmd.exe runs the local cargo.bat"


def test_vs_case_spawn_non_pr(tmp_path, monkeypatch):
    text = _spawn(tmp_path, monkeypatch, "feature-enable")
    for tag in ("ENVNAME", "GRANDNAME"):
        assert "GH_TOKEN" in {n.upper() for n in _names(text, tag)}, tag
    assert "PROBE GH_TOKEN True" in text
    home = [l for l in text.splitlines() if l.startswith("HOME=")][0][5:]
    assert home == os.environ.get("HOME", "")


# ---- FIX11b: repo-ult seams -------------------------------------------------------------------------------

_RU_CHILD = (
    "import os, subprocess, sys\n"
    "for k in sorted(os.environ): print('ENVNAME', k, os.environ[k] if k.upper() == 'GH_TOKEN' else '')\n"
    "r = subprocess.run([sys.executable, '-c', \"import os\\nfor k in sorted(os.environ): print('GRANDNAME', k)\"],"
    " capture_output=True, text=True, timeout=30)\n"
    "print(r.stdout)\n"
)


def test_repo_ult_run_cmd(tmp_path, monkeypatch):
    import repo_ult  # noqa: E402
    for k, v in _LEAKS.items():
        monkeypatch.setenv(k, v)
    cmd = {"argv": [sys.executable, "-c", _RU_CHILD], "cwd": str(tmp_path), "env": {"GH_TOKEN": "leak-cmd"}}
    pr = _task(tmp_path, "pr", "pr-review")
    log = tmp_path / "pr.log"
    assert repo_ult._run_cmd(cmd, log, pr) == 0
    text = log.read_text(encoding="utf-8", errors="replace")
    assert "leak-" not in text
    for tag in ("ENVNAME", "GRANDNAME"):
        names = {n.split()[0].upper() for n in _names(text, tag)}
        assert names, tag
        assert not names & {n.upper() for n in _LEAKS} and "GH_TOKEN" not in names, tag
    fe = _task(tmp_path, "fe", "feature-enable")
    log2 = tmp_path / "fe.log"
    assert repo_ult._run_cmd(cmd, log2, fe) == 0
    text2 = log2.read_text(encoding="utf-8", errors="replace")
    assert "ENVNAME GH_TOKEN leak-cmd" in text2
    assert "GRANDNAME GH_TOKEN" in text2


def test_baseline_worktree_env_composes(tmp_path):
    import baseline_worktree as bw  # noqa: E402
    out = bw._pr_env(child_env.for_task(_task(tmp_path, "pr", "pr-review"), {"PATH": "p"}), tmp_path / "nohooks")
    assert out["GIT_CONFIG_COUNT"] == "8"
    assert (out["GIT_CONFIG_KEY_0"], out["GIT_CONFIG_VALUE_0"]) == ("credential.helper", "")
    assert out["GIT_CONFIG_KEY_7"] == "core.hooksPath"
    assert out["GIT_CONFIG_KEY_1"] == "attr.tree"


def test_share_producer_scrubbed(tmp_path, monkeypatch):
    import shutil
    if not shutil.which("python3"):
        pytest.skip("python3 not on PATH: the shared producer needs python3")
    monkeypatch.setenv("GH_TOKEN", "leak-gh")
    repo = tmp_path / "repo"
    (repo / "runs").mkdir(parents=True)
    (repo / "probe.py").write_text(
        "import os\nprint('PRODUCER GH_TOKEN', 'GH_TOKEN' in os.environ)\nprint('HOME=' + os.environ.get('HOME', ''))\n",
        encoding="utf-8")

    def produce(task_dir):
        _cmd, paths, _used, _trig = validation_status._share_rewrite(
            "python3 probe.py 2>&1 | tail -5", {}, {"tree": "x", "commit": "c"}, "C1", repo / "runs", repo, 60.0,
            task_dir=task_dir)
        assert paths, "producer was not shared"
        return (repo / paths[0]).read_text(encoding="utf-8", errors="replace")

    pr = produce(_task(tmp_path, "pr", "pr-review"))
    assert "PRODUCER GH_TOKEN False" in pr and "leak-" not in pr
    assert "laiath-childenv-" in pr
    fe = produce(_task(tmp_path, "fe", "feature-enable"))  # negative control: non-pr-review keeps the env
    assert "PRODUCER GH_TOKEN True" in fe


def test_probe_cargo_env(tmp_path, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "leak-gh")
    repo = tmp_path / "repo"
    (repo / "laiath").mkdir(parents=True)
    calls = []

    class _P:
        returncode = 1
        stdout = ""
        stderr = ""

    def fake_run(argv, **kw):
        calls.append((list(argv), kw.get("env")))
        return _P()

    monkeypatch.setattr(validation_status.subprocess, "run", fake_run)
    monkeypatch.setattr(validation_status.shutil, "which", lambda n: "/x/cargo")
    ts = {"cases": [{"run": {"cmd": "cargo test -p x"}}]}
    validation_status._probe_libs(ts, repo, [], task_dir=_task(tmp_path, "pr", "pr-review"))
    argv, env = calls[-1]
    assert argv[:2] == ["cargo", "tree"] and env is not None
    assert "GH_TOKEN" not in env and "leak-gh" not in env.values()
    assert "laiath-childenv-" in env["HOME"]
    validation_status._probe_libs(ts, repo, [], task_dir=_task(tmp_path, "fe", "feature-enable"))
    assert calls[-1][1] == dict(os.environ)
    validation_status._probe_libs(ts, repo, [])
    assert calls[-1][1] is None
    # _run_gpu_exec: env reaches the spawn; default is None (inherit)
    calls.clear()
    E = {"A": "1"}
    validation_status._run_gpu_exec("local", "true", repo, env=E)
    assert calls[-1][1] is E
    validation_status._run_gpu_exec("local", "true", repo)
    assert calls[-1][1] is None


def test_github_credential_guard(tmp_path, monkeypatch, capsys):
    """FIX23 U1: pr-review run/exec/probe/ra/repo-ult refuse while a GitHub token variable is set. No spawns."""
    names = child_env.github_credential_names
    for hit in ("GH_TOKEN", "gh_token", "GITHUB_PAT_X", "GH_ENTERPRISE_TOKEN", "GITHUB_PATH"):  # GITHUB_PATH: user's rule
        assert names({hit: "x"}) == [hit], hit
    for miss in ("GH_HOST", "GITHUB_ACTIONS"):
        assert names({miss: "x"}) == [], miss
    assert names({"GH_TOKEN": ""}) == []
    assert names({"GITHUB_TOKEN": "v", "GH_TOKEN": "v"}) == ["GH_TOKEN", "GITHUB_TOKEN"]

    pr = _task(tmp_path, "pr", "pr-review")
    fe = _task(tmp_path, "fe", "feature-enable")
    monkeypatch.setenv("GH_TOKEN", "SECRETVALUE")
    called = []

    def stub(name):
        def f(*a, **k):
            called.append(name)
            return 0
        return f

    for n in ("cmd_run", "cmd_exec", "cmd_probe", "cmd_ra", "cmd_detach", "cmd_run_many", "cmd_repo_ult"):
        monkeypatch.setattr(validation_status, n, stub(n))
    monkeypatch.setattr(validation_status, "_plain_run_refused", lambda a: None)

    argvs = [["run", str(pr), "V01"], ["run", str(pr), "V01", "--detach"], ["run", str(pr), "--tier", "tier0"],
             ["probe", str(pr)], ["probe", str(pr), "--detach"], ["ra", str(pr)],
             ["exec", str(pr), "--tag", "t", "--cap-min", "1", "--", "echo", "x"],
             ["repo-ult", str(pr)], ["repo-ult", str(pr), "--detach"]]
    for argv in argvs:
        capsys.readouterr()
        assert validation_status.main(argv) == 6, argv
        out = capsys.readouterr().out
        assert "REFUSED github-credential-in-env names=GH_TOKEN" in out, argv
        assert "SECRETVALUE" not in out
    assert called == []

    import repo_ult
    assert repo_ult.main([str(pr)]) == 6
    out = capsys.readouterr().out
    assert "REFUSED github-credential-in-env names=GH_TOKEN" in out and "SECRETVALUE" not in out

    # other task types are not refused by the guard
    assert validation_status.main(["run", str(fe), "V01"]) == 0
    assert called == ["cmd_run"]

    # NEGATIVE CONTROL: guard call removed -> the pr-review run reaches the command function
    monkeypatch.setattr(validation_status, "_github_credential_refusal", lambda td: None)
    called.clear()
    assert validation_status.main(["run", str(pr), "V01"]) == 0
    assert called == ["cmd_run"]


def test_github_credential_guard_subdir(tmp_path, monkeypatch, capsys):
    """FIX24 U1: a relative task path is resolved like the commands do (repo root), from any cwd. No spawns."""
    import repo_ult
    repo = tmp_path / "repo"
    (repo / ".laiath" / "tasks").mkdir(parents=True)
    (repo / "sub").mkdir()
    td = repo / ".laiath" / "tasks" / "t"
    td.mkdir()
    (td / "task.json").write_text(json.dumps({"meta": {"task_type": "pr-review"}}), encoding="utf-8")
    monkeypatch.setattr(validation_status, "get_repo_root", lambda: repo)
    monkeypatch.setenv("GH_TOKEN", "SECRETVALUE")
    called = []

    def stub(name):
        def f(*a, **k):
            called.append(name)
            return 0
        return f

    for n in ("cmd_run", "cmd_exec", "cmd_probe", "cmd_ra", "cmd_detach", "cmd_run_many", "cmd_repo_ult"):
        monkeypatch.setattr(validation_status, n, stub(n))
    monkeypatch.setattr(validation_status, "_plain_run_refused", lambda a: None)
    rel = ".laiath/tasks/t"
    argvs = [["run", rel, "V01"], ["run", rel, "--tier", "tier0", "--detach"], ["probe", rel],
             ["exec", rel, "--tag", "t", "--cap-min", "1", "--", "echo", "x"]]
    for where in (repo / "sub", repo):
        monkeypatch.chdir(where)
        for argv in argvs:
            capsys.readouterr()
            assert validation_status.main(argv) == 6, (where.name, argv)
            out = capsys.readouterr().out
            assert "REFUSED github-credential-in-env names=GH_TOKEN" in out and "SECRETVALUE" not in out
    assert called == []

    monkeypatch.chdir(repo / "sub")
    monkeypatch.setattr(repo_ult, "__file__", str(repo / ".laiath" / "scripts" / "repo_ult.py"))
    capsys.readouterr()
    assert repo_ult.main([rel]) == 6
    assert "REFUSED github-credential-in-env names=GH_TOKEN" in capsys.readouterr().out

    # NEGATIVE CONTROL: the pre-FIX24 cwd-only body lets the sub/ call reach the command function
    monkeypatch.setattr(validation_status, "_github_credential_refusal",
                        lambda t: child_env.refusal_line(Path(t), os.environ))
    assert validation_status.main(["run", rel, "V01"]) == 0
    assert called == ["cmd_run"]


_WRAPPER = 'import os, sys\nprint("WRAP-HOME=" + os.environ.get("HOME", ""))\nprint("WRAP-ARGS=" + " ".join(sys.argv[1:]))\n'


def test_remote_transport_keeps_real_home(tmp_path, monkeypatch):
    """HG-007: the trusted exec wrapper (the ssh transport run by harness code) of a pr-review task inherits the caller
    env, so ssh finds the real known_hosts and identity, for a gpu RA row and a gpu case alike; a scrubbed PR-code child
    (local case, local RA) never sees the real HOME (negative control)."""
    real = tmp_path / "realhome-marker"
    real.mkdir()
    monkeypatch.setenv("HOME", str(real))
    if os.name == "nt":
        monkeypatch.setenv("USERPROFILE", str(real))
    task = _task(tmp_path, "pr", "pr-review")
    script = tmp_path / "wrap.py"
    script.write_text(_WRAPPER, encoding="utf-8")
    wrapper = f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"'
    monkeypatch.setenv("LAIATH_GPU_EXEC", wrapper)
    repo = tmp_path / "repo"
    repo.mkdir()

    def home_of(out):
        return [ln for ln in out.splitlines() if ln.startswith("WRAP-HOME=")][0][len("WRAP-HOME="):]

    # gpu RA row: the wrapper (transport) gets the caller's HOME
    run, why, _ = validation_status._ra_prepare({"machine": "gpu", "cmd": "x"}, task, repo, "h", [], sync=False)
    assert run is not None, why
    rc, out = run("echo ra")
    assert rc == 0 and "realhome-marker" in home_of(out) and "WRAP-ARGS=export LAIATH_TEST_GPU=1; echo ra" in out, out
    # gpu case: no case env (the transport inherits os.environ), the wrapped command reaches the wrapper
    runs = tmp_path / "runs"
    runs.mkdir()
    log = tmp_path / "case.log"
    cmd = validation_status._gpu_wrapped_cmd(wrapper, "tag-c1", "", "echo case")
    _cap, _live, case_env = validation_status._make_watch(REPO, task, runs, "w", "C1", "tag-c1", log, "gpu", wrapper,
                                                          cmd)
    # the transport keeps the caller env: nothing (inherit) or the caller env plus LAIATH_TASK_DIR
    assert case_env is None or all(case_env.get(k) == v for k, v in os.environ.items()), "caller env changed"
    validation_status._exec_logged(cmd, log, REPO, 60.0, env=case_env)
    text = log.read_text(encoding="utf-8", errors="replace")
    assert "realhome-marker" in home_of(text), text[-400:]

    # NEGATIVE CONTROL: the scrubbed PR-code child (a local case and a local RA row) runs the same program with a
    # scratch HOME, never the real one, even though LAIATH_GPU_EXEC itself is kept
    _c2, _l2, local_env = validation_status._make_watch(REPO, task, runs, "w2", "C2", "tag-c2", tmp_path / "c2.log",
                                                        "local", None, "x")
    assert local_env["LAIATH_GPU_EXEC"] == wrapper
    assert "realhome-marker" not in local_env["HOME"] and "laiath-childenv-" in local_env["HOME"]
    if os.name == "nt":
        assert "realhome-marker" not in local_env["USERPROFILE"]
    log2 = tmp_path / "local.log"
    validation_status._exec_logged(f"{wrapper} local", log2, REPO, 60.0, env=local_env)
    h2 = home_of(log2.read_text(encoding="utf-8", errors="replace"))
    assert "realhome-marker" not in h2 and "laiath-childenv-" in h2, h2
    run_l, _w, _h = validation_status._ra_prepare({"machine": "local", "cmd": "x"}, task, repo, "h", [])
    _rc, out_l = run_l(f"{wrapper} ra-local")
    assert "realhome-marker" not in home_of(out_l) and "laiath-childenv-" in home_of(out_l), out_l


def test_remote_line_and_make_watch_print(tmp_path, capsys):
    """HG-018: a non-local exec wrapper of a pr-review task prints the CHILD-ENV remote line; other tasks print none."""
    pr = _task(tmp_path, "pr", "pr-review")
    fe = _task(tmp_path, "fe", "feature-enable")
    wrapper = "ssh -o BatchMode=yes box1"
    line = child_env.remote_line(pr, wrapper)
    assert line == "CHILD-ENV scrub=pr-review-remote transport=caller-env box-env=login wrapper=ssh", line
    assert child_env.remote_line(fe, wrapper) is None
    runs = tmp_path / "runs"
    runs.mkdir()
    capsys.readouterr()
    validation_status._make_watch(REPO, pr, runs, "w", "C1", "tag-c1", tmp_path / "c.log", "gpu", wrapper, "x")
    assert line in capsys.readouterr().out.splitlines()
    validation_status._make_watch(REPO, fe, runs, "w2", "C2", "tag-c2", tmp_path / "c2.log", "gpu", wrapper, "x")
    assert "CHILD-ENV" not in capsys.readouterr().out


def test_remote_case_env_carries_task_dir(tmp_path):
    """A remote gpu case gets LAIATH_TASK_DIR (repo-relative) so the wrapper ships the task's scenario files
    without LAIATH_GPU_SYNC; a task dir outside the repo gets no env (None, inherit)."""
    runs = tmp_path / "runs"
    runs.mkdir()
    task = REPO / ".laiath" / "tasks" / "x-task"
    _c, _l, env = validation_status._make_watch(REPO, task, runs, "w", "C1", "tag-c1", tmp_path / "c.log", "gpu",
                                                "ssh box1", "x")
    assert env is not None and env["LAIATH_TASK_DIR"] == ".laiath/tasks/x-task", env and env.get("LAIATH_TASK_DIR")
    out = _task(tmp_path, "fe2", "feature-enable")
    _c, _l, env2 = validation_status._make_watch(tmp_path / "other-repo", out, runs, "w2", "C2", "tag-c2", tmp_path / "c2.log", "gpu",
                                                 "ssh box1", "x")
    assert env2 is None


def test_ra_local_scrubbed(tmp_path, monkeypatch):
    """FIX24 U2: a local `ra` check on a pr-review task runs with the scrubbed environment."""
    monkeypatch.setenv("GH_TOKEN", "leak-gh")
    cmd = 'python -c "import os; print(\'RA-GH\', \'GH_TOKEN\' in os.environ)"'
    chk = {"machine": "local", "cmd": cmd}
    repo = tmp_path / "repo"
    repo.mkdir()
    run, why, _ = validation_status._ra_prepare(chk, _task(tmp_path, "pr", "pr-review"), repo, "h", [])
    assert run is not None, why
    rc, out = run(cmd)
    assert "RA-GH False" in out and "leak-" not in out, out
    run2, _w, _h = validation_status._ra_prepare(chk, _task(tmp_path, "fe", "feature-enable"), repo, "h", [])
    rc2, out2 = run2(cmd)
    assert "RA-GH True" in out2, out2
    rc3, out3 = validation_status._run_shell(cmd, repo)  # no base_env: unchanged
    assert "RA-GH True" in out3, out3
