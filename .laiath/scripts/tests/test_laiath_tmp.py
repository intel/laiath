#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for laiath_tmp.py (unified temp root). Run: python3 -m pytest -q this file."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import json
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
CHECKOUT = SCRIPTS.parents[1]
REAL_BASE = CHECKOUT / ".laiath" / "tmp"          # test dirs live here, never in the system temp dir
sys.path.insert(0, str(SCRIPTS))
import laiath_tmp  # noqa: E402

OLD = 3 * 86400


def _age(path, seconds=OLD):
    t = time.time() - seconds
    os.utime(path, (t, t), follow_symlinks=False)


def _age_tree(path, seconds=OLD):
    """Age a dir and its `.owner` stamp (a sweep of a stamped dir uses the newer of the two)."""
    _age(path, seconds)
    if (Path(path) / ".owner").exists():
        _age(Path(path) / ".owner", seconds)


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _stamp(d, pid, pid_start="auto"):
    d.mkdir(parents=True, exist_ok=True)
    if pid_start == "auto":
        pid_start = laiath_tmp._proc_start(pid)
    (d / ".owner").write_text(json.dumps({"v": 1, "pid": pid, "sid": None, "start": 0, "pid_start": pid_start}))


@pytest.fixture
def sid_env(monkeypatch):
    for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID", "LAIATH_CACHE_DIR"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


@pytest.fixture
def root(monkeypatch):
    """LAIATH_TMP_ROOT -> <private>/.laiath/tmp, so the real run root is never touched."""
    REAL_BASE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t-laiath-tmp-", dir=str(REAL_BASE)) as td:
        r = Path(td) / ".laiath" / "tmp"
        monkeypatch.setenv("LAIATH_TMP_ROOT", str(r))
        monkeypatch.delenv("TMPDIR", raising=False)
        monkeypatch.delenv("GIT_CEILING_DIRECTORIES", raising=False)
        yield r


def test_no_import_time_side_effect():
    REAL_BASE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t-laiath-tmp-", dir=str(REAL_BASE)) as td:
        target = Path(td) / "never"
        e = dict(os.environ, LAIATH_TMP_ROOT=str(target))
        r = subprocess.run([sys.executable, "-c", "import laiath_tmp"], cwd=str(SCRIPTS), env=e,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert not target.exists()


def test_base_override_and_default(root, monkeypatch):
    assert laiath_tmp.base() == root
    monkeypatch.delenv("LAIATH_TMP_ROOT")
    assert laiath_tmp.base() == CHECKOUT / ".laiath" / "tmp"
    assert laiath_tmp.checkout_root() == CHECKOUT


def test_run_root_created_with_sentinels(root):
    rr = laiath_tmp.run_root()
    assert rr == root / "run" and rr.is_dir()
    assert (rr / ".laiath").is_dir() and (rr / ".git").is_dir()
    assert os.listdir(rr / ".laiath") == [] and os.listdir(rr / ".git") == []


def test_mkdtemp_every_dir_has_own_sentinels(root):
    a, b = laiath_tmp.mkdtemp("a-"), laiath_tmp.mkdtemp("b-")
    assert a != b
    for d in (a, b):
        # the name carries the creator pid so a sweep can tell a live owner from a dead one
        assert Path(d).parent == root / "run" and os.path.basename(d).startswith((f"{os.getpid()}-a-", f"{os.getpid()}-b-"))
        assert os.path.isdir(os.path.join(d, ".laiath")) and os.path.isdir(os.path.join(d, ".git"))


def test_mkstemp_under_run_root(root):
    fd, p = laiath_tmp.mkstemp("f-", ".txt")
    os.close(fd)
    assert Path(p).parent == root / "run" and p.endswith(".txt")


def test_scratch_dir_outside_run(root):
    for name in ("worktrees", "plan-explore"):
        d = laiath_tmp.scratch_dir(name)
        assert d == root / name and d.is_dir()


def test_env_sets_vars_and_ceiling(root):
    e = laiath_tmp.env({"PATH": "/x"})
    rr = str(root / "run")
    assert e["TMPDIR"] == e["TEMP"] == e["TMP"] == rr and e["PATH"] == "/x"
    assert e["GIT_CEILING_DIRECTORIES"] == os.path.realpath(root)


def test_env_extends_existing_ceiling(root):
    e = laiath_tmp.env({"GIT_CEILING_DIRECTORIES": "/keep/me"})
    assert e["GIT_CEILING_DIRECTORIES"].split(os.pathsep) == ["/keep/me", os.path.realpath(root)]
    assert laiath_tmp.env(e)["GIT_CEILING_DIRECTORIES"] == e["GIT_CEILING_DIRECTORIES"]


def test_env_replaces_own_tmpdir_outside_run_root(root):
    e = laiath_tmp.env({"TMPDIR": "/somewhere/else", "TMP": "/a", "TEMP": "/b"})
    assert e["TMPDIR"] == e["TEMP"] == e["TMP"] == str(root / "run")


def test_env_nesting_keeps_inner_tmpdir(root):
    inner = laiath_tmp.mkdtemp("outer-")
    e = laiath_tmp.env({"TMPDIR": inner})
    assert e["TMPDIR"] == e["TEMP"] == e["TMP"] == inner
    child = tempfile.mkdtemp(dir=inner)           # a child dir made inside a private dir
    assert os.path.dirname(child) == inner


def test_use_for_process(root, monkeypatch):
    for k in ("TMPDIR", "TEMP", "TMP", "GIT_CEILING_DIRECTORIES"):
        monkeypatch.setenv(k, "/placeholder")      # setenv records the original so teardown restores it
    monkeypatch.setattr(tempfile, "tempdir", None)
    r = laiath_tmp.use_for_process()
    assert r == root / "run"
    assert os.environ["TMPDIR"] == os.environ["TEMP"] == os.environ["TMP"] == str(r)
    assert tempfile.gettempdir() == str(r)
    # the preset ceiling entry is kept and the helper's is appended (contract: env() extends, never replaces)
    assert os.environ["GIT_CEILING_DIRECTORIES"].split(os.pathsep) == ["/placeholder", os.path.realpath(root)]


def test_sweep_age_rule_and_keeps(root, monkeypatch):
    rr = laiath_tmp.run_root()
    old_dir, fresh_dir, old_file = rr / f"{_dead_pid()}-old-ab12cd_9", rr / "y-fresh", rr / "z-old.txt"
    old_dir.mkdir(); (old_dir / "inner").write_text("1")
    fresh_dir.mkdir(); old_file.write_text("2")
    live = Path(laiath_tmp.mkdtemp("live-"))
    cur = rr / "cur-tmpdir"; cur.mkdir()
    victim = root / "victim"; victim.mkdir(); (victim / "keep").write_text("3")
    link = rr / "a-link"; os.symlink(victim, link)
    for p in (old_dir, old_file, live, cur, rr / ".laiath", rr / ".git"):
        _age(p)
    _age(link)
    wt, pe = laiath_tmp.scratch_dir("worktrees") / "w1", laiath_tmp.scratch_dir("plan-explore") / "c.json"
    wt.mkdir(); pe.write_text("{}")
    _age(wt); _age(pe)
    monkeypatch.setenv("TMPDIR", str(cur))
    n = laiath_tmp.sweep()
    assert n == 3 and not old_dir.exists() and not old_file.exists() and not os.path.lexists(link)
    assert (victim / "keep").exists()                                  # the symlink target is never followed
    assert fresh_dir.exists() and live.exists() and cur.exists()
    assert (rr / ".laiath").is_dir() and (rr / ".git").is_dir()
    assert wt.exists() and pe.exists()                                 # worktrees/ and plan-explore/ are not swept
    assert laiath_tmp.sweep() == 0


def test_sweep_min_age_param(root):
    rr = laiath_tmp.run_root()
    d = rr / f"{_dead_pid()}-ab12cd_9"; d.mkdir(); _age(d, 100)
    assert laiath_tmp.sweep() == 0 and d.exists()
    assert laiath_tmp.sweep(min_age_s=10) == 1 and not d.exists()


def test_sweep_scratch(root):
    sc = laiath_tmp.scratch_dir("plan-explore")
    old, new = sc / "old.json", sc / "new.json"
    old.write_text("{}"); new.write_text("{}")
    _age(old, 8 * 86400)
    assert laiath_tmp.sweep_scratch("plan-explore") == 1
    assert not old.exists() and new.exists()


def test_cli_prints_run_root_and_sweeps(root):
    e = dict(os.environ, LAIATH_TMP_ROOT=str(root))
    script = str(SCRIPTS / "laiath_tmp.py")
    r = subprocess.run([sys.executable, script], env=e, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("/.laiath/tmp/run"), r.stdout
    assert Path(r.stdout.strip()).is_dir()
    stale = Path(r.stdout.strip()) / f"{_dead_pid()}-ab12cd_9"; stale.mkdir(); _age(stale)
    r = subprocess.run([sys.executable, script, "--sweep"], env=e, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "1" and not stale.exists()


def _walk_up(start: str, marker: str) -> str:
    p = os.path.realpath(start)
    while True:
        if os.path.exists(os.path.join(p, marker)):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            return ""
        p = parent


def _git_env(helper_env: bool):
    e = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_CEILING_DIRECTORIES")}
    return laiath_tmp.env(e) if helper_env else e


def test_root_walk_isolation_real_checkout(monkeypatch):
    """Real run root on purpose: the walks are about the real checkout. Positive: helper dir; control: no sentinels."""
    monkeypatch.delenv("LAIATH_TMP_ROOT", raising=False)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    sys.path.insert(0, str(CHECKOUT / ".claude" / "hooks"))
    try:
        import _claim_ledger
    finally:
        sys.path.remove(str(CHECKOUT / ".claude" / "hooks"))
    real = os.path.realpath(CHECKOUT)
    priv = laiath_tmp.mkdtemp("walk-")
    plain = tempfile.mkdtemp(prefix="walk-nosent-", dir=str(laiath_tmp.run_root().parent))
    try:
        rr = os.path.realpath(laiath_tmp.run_root())
        # (1) ledger project-root walk stops at the private dir
        assert os.path.realpath(_claim_ledger.project_root(priv)) == os.path.realpath(priv) != real
        # (2) the `.laiath` and `.git` ancestor loops stop at the private dir
        assert _walk_up(priv, ".laiath") == os.path.realpath(priv)
        assert _walk_up(priv, ".git") == os.path.realpath(priv)
        # (3) git rev-parse from inside never prints the checkout
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=priv, env=_git_env(True),
                           capture_output=True, text=True)
        top = r.stdout.strip()
        # a non-zero exit with empty stdout is the isolation; realpath('') would be the cwd, so compare only a printed path
        assert r.returncode != 0 or os.path.realpath(top).startswith(rr + os.sep), (r.returncode, top)
        assert not top or os.path.realpath(top) != real, (r.returncode, top)
        # negative control: a dir without sentinels resolves to the real checkout on every walk
        assert os.path.realpath(_claim_ledger.project_root(plain)) == real
        assert _walk_up(plain, ".laiath") == real
        assert _walk_up(plain, ".git") == real
        c = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=plain, env=_git_env(False),
                           capture_output=True, text=True)
        assert c.returncode == 0 and os.path.realpath(c.stdout.strip()) == real, (c.returncode, c.stdout, c.stderr)
    finally:
        shutil.rmtree(priv, ignore_errors=True)
        shutil.rmtree(plain, ignore_errors=True)


def test_nesting_child_dir_inherits_private_root(monkeypatch):
    monkeypatch.delenv("LAIATH_TMP_ROOT", raising=False)
    priv = laiath_tmp.mkdtemp("nest-")
    try:
        e = laiath_tmp.env({"TMPDIR": priv})
        assert e["TMPDIR"] == priv
        child = tempfile.mkdtemp(dir=e["TMPDIR"])
        assert os.path.dirname(child) == priv
    finally:
        shutil.rmtree(priv, ignore_errors=True)


# ---- layout API: session/task/shared/cache dirs, stamps, pid-aware sweep ----------------------------------------------

def test_two_sids_two_dirs(root, sid_env):
    a = laiath_tmp.session_dir({"session_id": "aaaaaaaa-1111"})
    b = laiath_tmp.session_dir({"session_id": "bbbbbbbb-2222"})
    assert a != b and a.parent == b.parent == root / "s" and a.name == "aaaaaaaa" and a.is_dir()


def test_session_key_env_payload_and_fallback(root, sid_env):
    sid_env.setenv("CLAUDE_CODE_SESSION_ID", "envsid-xyz-123")
    assert laiath_tmp.session_key({"session_id": "other"}) == "envsid-x"           # env wins over payload
    sid_env.setenv("LAIATH_SESSION_ID", "different")                               # conflicting env names -> payload
    assert laiath_tmp.session_id({"session_id": "pl"}) == "pl"
    assert laiath_tmp.session_id() is None
    sid_env.delenv("CLAUDE_CODE_SESSION_ID"); sid_env.delenv("LAIATH_SESSION_ID")
    assert laiath_tmp.session_key() == f"p{os.getppid()}"                          # never a shared literal
    assert laiath_tmp.session_key({"session_id": "a/b c"}) == "a_b_c"


def test_owner_stamp_keys_and_refresh(root, sid_env):
    d = laiath_tmp.session_dir({"session_id": "stamp-sid-1"})
    o = json.loads((d / ".owner").read_text())
    assert set(o) == {"v", "pid", "sid", "start", "pid_start"}
    assert o["v"] == 1 and o["pid"] == os.getppid() and o["sid"] == "stamp-sid-1"
    _age_tree(d)
    old = (d / ".owner").stat().st_mtime
    laiath_tmp.session_dir({"session_id": "stamp-sid-1"})
    assert (d / ".owner").stat().st_mtime > old                                    # every call = last use


def test_task_dir_pointer_and_task_less(root, sid_env, tmp_path):
    co = tmp_path / "co"
    (co / ".laiath" / ".sessions").mkdir(parents=True)
    (co / ".laiath" / ".sessions" / "tsid1234.task").write_text(".laiath/tasks/12-24-demo\n")
    pl = {"session_id": "tsid1234-x"}
    pl_short = {"session_id": "tsid1234"}
    assert laiath_tmp.task_key(co, pl_short) == "12-24-demo"
    assert laiath_tmp.task_dir(co, pl_short) == root / "t" / "12-24-demo"
    a = laiath_tmp.task_key(co, {"session_id": "nosid-aaa"})
    b = laiath_tmp.task_key(co, {"session_id": "nosid-bbb"})
    assert a.startswith("no-task-") and a != b                                      # task-less sessions never share
    assert laiath_tmp.task_key(co, pl).startswith("no-task-")                       # no pointer file for this sid


def test_task_key_sanitised(root, sid_env, tmp_path):
    co = tmp_path / "co"
    (co / ".laiath").mkdir(parents=True)
    (co / ".laiath" / ".current-task").write_text(".laiath/tasks/we ird:name\n")
    assert laiath_tmp.task_key(co) == "we_ird_name"
    (co / ".laiath" / ".current-task").write_text("..\n")
    assert laiath_tmp.task_key(co).startswith("no-task-")


def test_shared_dir_never_swept(root):
    d = laiath_tmp.shared_dir()
    assert d == root / "shared" and not (d / ".owner").exists()
    f = d / "keep"; f.write_text("1"); _age(f); _age(d)
    laiath_tmp.sweep_all()
    assert f.exists()


def test_cache_dir_default_env_and_name(root, sid_env, tmp_path):
    assert laiath_tmp.cache_root() == CHECKOUT / ".laiath" / "cache"
    sid_env.setenv("LAIATH_CACHE_DIR", str(tmp_path / "c"))
    d = laiath_tmp.cache_dir("venvs/bfcl")
    assert d == tmp_path / "c" / "venvs" / "bfcl" and d.is_dir()
    assert laiath_tmp.cache_dir() == tmp_path / "c"
    with pytest.raises(ValueError):
        laiath_tmp.cache_dir("../x")


def test_cache_dir_legacy_one_line_nothing_moved(root, sid_env, tmp_path, capsys):
    sid_env.setenv("LAIATH_CACHE_DIR", str(tmp_path / "c"))
    legacy = tmp_path / "old-refs"; legacy.mkdir(); (legacy / "f").write_text("x")
    laiath_tmp._LEGACY_WARNED.discard(str(legacy))
    assert laiath_tmp.cache_dir("refs", legacy=legacy) == legacy
    assert laiath_tmp.cache_dir("refs", legacy=legacy) == legacy
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "legacy cache" in err[0] and str(tmp_path / "c" / "refs") in err[0]
    assert not (tmp_path / "c" / "refs").exists() and (legacy / "f").exists()      # nothing moved or copied
    (tmp_path / "c" / "refs").mkdir(parents=True)                                  # new dir exists -> new wins
    assert laiath_tmp.cache_dir("refs", legacy=legacy) == tmp_path / "c" / "refs"


def test_pid_alive_and_reuse_guard():
    assert laiath_tmp._pid_alive(os.getpid(), laiath_tmp._proc_start(os.getpid()))
    assert not laiath_tmp._pid_alive(_dead_pid())
    start = laiath_tmp._proc_start(os.getpid())
    if start is not None:                                                           # /proc present
        assert not laiath_tmp._pid_alive(os.getpid(), start + 12345)                # same pid, other process
    assert not laiath_tmp._pid_alive("junk") and not laiath_tmp._pid_alive(-1)


def test_sweep_keeps_live_owner_made_by_another_process(root):
    rr = laiath_tmp.run_root()
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        live = rr / f"{sleeper.pid}-job"; _stamp(live, sleeper.pid); _age_tree(live)
        dead_pid = _dead_pid()
        dead = rr / f"{dead_pid}-job"; _stamp(dead, dead_pid); _age_tree(dead)
        reused = rr / "reused-job"; _stamp(reused, sleeper.pid, pid_start=1); _age_tree(reused)   # pid alive, other start
        assert laiath_tmp.sweep() == 2
        assert live.exists() and not dead.exists() and not reused.exists()         # positive control: dead owner removed
    finally:
        sleeper.kill(); sleeper.wait()


def test_sweep_unstamped_legacy_dir_kept_and_include_legacy(root):
    rr = laiath_tmp.run_root()
    leg = rr / "tmpabc123"; leg.mkdir(); _age(leg, 3 * 86400)
    assert laiath_tmp.sweep() == 0 and leg.exists()                                 # unstamped, no pid prefix: kept
    assert laiath_tmp.sweep(include_legacy=True) == 0 and leg.exists()              # 3 d < 7 d
    _age(leg, 8 * 86400)
    assert laiath_tmp.sweep(include_legacy=True) == 1 and not leg.exists()


def test_sweep_files_by_pid_prefix(root):
    rr = laiath_tmp.run_root()
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        live, dead = rr / f"{sleeper.pid}-f.txt", rr / f"{_dead_pid()}-f.txt"
        live.write_text("1"); dead.write_text("2"); _age(live); _age(dead)
        assert laiath_tmp.sweep() == 1 and live.exists() and not dead.exists()
    finally:
        sleeper.kill(); sleeper.wait()


def test_mkstemp_name_carries_pid(root):
    fd, p = laiath_tmp.mkstemp("f-", ".txt")
    os.close(fd)
    assert os.path.basename(p).startswith(f"{os.getpid()}-f-")


@pytest.mark.parametrize("sub,ttl_days", [("s", 7), ("t", 30)])
def test_sweep_all_session_and_task_ttl(root, sub, ttl_days):
    dead = _dead_pid()
    fresh, edge, old, unstamped = (root / sub / n for n in ("fresh", "edge", "old", "legacy"))
    for d in (fresh, edge, old):
        _stamp(d, dead)
    unstamped.mkdir(parents=True)
    _age_tree(edge, (ttl_days - 1) * 86400); _age_tree(old, (ttl_days + 1) * 86400); _age(unstamped, 99 * 86400)
    res = laiath_tmp.sweep_all()
    assert res[sub] == 1 and not old.exists()
    assert fresh.exists() and edge.exists() and unstamped.exists()                  # only stamped dirs past the TTL go
    assert sum(res.values()) == 1


def test_sweep_all_stamp_touch_counts_as_use(root):
    d = root / "s" / "touched"; _stamp(d, _dead_pid())
    _age(d, 40 * 86400)                                                             # dir old, `.owner` fresh
    assert laiath_tmp.sweep_all()["s"] == 0 and d.exists()


def test_sweep_all_live_owner_kept_when_old(root):
    d = root / "t" / "livejob"; _stamp(d, os.getpid()); _age_tree(d, 90 * 86400)
    assert laiath_tmp.sweep_all()["t"] == 0 and d.exists()


def test_sweep_all_cache_only_stamped(root, sid_env, tmp_path):
    sid_env.setenv("LAIATH_CACHE_DIR", str(tmp_path / "c"))
    cache = tmp_path / "c"
    refs = laiath_tmp.cache_dir("refs"); stamped = cache / "scratch-x"
    _stamp(stamped, _dead_pid())
    (refs / "repo").mkdir(); _age(refs, 90 * 86400); _age_tree(stamped, 40 * 86400)
    assert laiath_tmp.sweep_all()["cache"] == 1
    assert refs.exists() and (refs / "repo").exists() and not stamped.exists()


def test_cli_stable_path_with_env(root):
    e = dict(os.environ, LAIATH_TMP_ROOT=str(root), CLAUDE_CODE_SESSION_ID="cli-sid-stable-1")
    for k in ("CLAUDE_SESSION_ID", "LAIATH_SESSION_ID"):
        e.pop(k, None)
    script = str(SCRIPTS / "laiath_tmp.py")
    outs = [subprocess.run([sys.executable, script, "--session-dir"], env=e, capture_output=True, text=True).stdout.strip()
            for _ in range(2)]
    assert outs[0] == outs[1] == str(root / "s" / "cli-sid-")
    e["CLAUDE_CODE_SESSION_ID"] = "other-sid-zzz"
    other = subprocess.run([sys.executable, script, "--session-dir"], env=e, capture_output=True, text=True).stdout.strip()
    assert other != outs[0]


def test_cli_task_cache_and_sweep_flags(root, tmp_path):
    e = dict(os.environ, LAIATH_TMP_ROOT=str(root), LAIATH_CACHE_DIR=str(tmp_path / "c"), CLAUDE_CODE_SESSION_ID="cli-sid-2")
    script = str(SCRIPTS / "laiath_tmp.py")
    t = subprocess.run([sys.executable, script, "--task-dir"], env=e, capture_output=True, text=True)
    assert t.returncode == 0 and Path(t.stdout.strip()).parent == root / "t" and Path(t.stdout.strip()).is_dir()
    c = subprocess.run([sys.executable, script, "--cache-dir", "venvs/bfcl"], env=e, capture_output=True, text=True)
    assert c.stdout.strip() == str(tmp_path / "c" / "venvs" / "bfcl")
    sw = subprocess.run([sys.executable, script, "--sweep", "--include-legacy"], env=e, capture_output=True, text=True)
    assert sw.returncode == 0 and sw.stdout.strip() == "0"


def test_session_dir_owner_is_parent_pid_and_sweep_follows_it(root, sid_env):
    d = laiath_tmp.session_dir({"session_id": "ppid-sid-1"})
    o = json.loads((d / ".owner").read_text())
    assert o["pid"] == os.getppid() and o["pid_start"] == laiath_tmp._proc_start(os.getppid())
    _age_tree(d, 90 * 86400)                                   # far past the TTL, stamped pid alive: kept
    assert laiath_tmp.sweep_all()["s"] == 0 and d.exists()
    _stamp(d, _dead_pid()); _age_tree(d, 90 * 86400)           # same dir, stamped pid dead: removed
    assert laiath_tmp.sweep_all()["s"] == 1 and not d.exists()


def test_sweep_date_prefixed_unstamped_dir_kept(root):
    rr = laiath_tmp.run_root()
    d = rr / "20261224-foo"; d.mkdir(); _age(d, 2 * 86400)
    assert laiath_tmp.sweep(min_age_s=86400) == 0 and d.exists()                    # date prefix is not a pid: legacy, kept


def test_sweep_real_pid_prefixed_dead_dir_removed(root):
    rr = laiath_tmp.run_root()
    d = rr / f"{_dead_pid()}-ab12cd_9"; d.mkdir(); _age(d)
    assert laiath_tmp.sweep() == 1 and not d.exists()


def test_orphan_stamps_own_pid_and_removed_past_ttl(root, sid_env, monkeypatch):
    monkeypatch.setattr(os, "getppid", lambda: 1)
    d = laiath_tmp.session_dir({"session_id": "orphan-sess"})
    assert json.loads((d / ".owner").read_text())["pid"] == os.getpid()
    assert laiath_tmp._owner_pid() == os.getpid()
    # own pid is alive, so a fresh-enough dir is kept; a dead owner past TTL is removed
    _stamp(d, _dead_pid()); _age_tree(d, 8 * 86400)
    assert laiath_tmp.sweep_all()["s"] >= 1 and not d.exists()


def test_sweep_unstamped_pid_prefixed_dir_without_random_tail_kept(root):
    rr = laiath_tmp.run_root()
    d = rr / f"{_dead_pid()}-foo"; d.mkdir(); _age(d, 2 * 86400)
    assert laiath_tmp.sweep() == 0 and d.exists()                                   # not the form mkdtemp creates: legacy, kept


def test_orphan_never_stamps_pid_one_and_is_swept_after_ttl(root, sid_env, monkeypatch):
    monkeypatch.setattr(os, "getppid", lambda: 1)
    d = laiath_tmp.task_dir(payload={"session_id": "orphan-task"})
    assert json.loads((d / ".owner").read_text())["pid"] != 1
    _stamp(d, _dead_pid()); _age_tree(d, 31 * 86400)
    assert laiath_tmp.sweep_all()["t"] >= 1 and not d.exists()


def test_cache_dir_env_param_wins_without_mutating_environ(root, sid_env, tmp_path):
    sid_env.delenv("LAIATH_CACHE_DIR", raising=False)
    before = dict(os.environ)
    got = laiath_tmp.cache_dir("x", env={"LAIATH_CACHE_DIR": str(tmp_path / "e")})
    assert got == tmp_path / "e" / "x" and dict(os.environ) == before
