# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Install a missing debugger tool once per environment, inside a time cap (plan.md section K1).

`ensure(cap_s)` resolves every tool the live capture needs (Linux gdb, eu-stack, ps, py-spy; Windows procdump,
py-spy, cdb).  For each one that is missing it runs the OS/privilege installer once, behind the
LAIATH_DBG_AUTOINSTALL switch (K2), under a marker file that makes the attempt once per environment (K3), with the
proxy taken from the environment only (K4).  It returns a per-tool result dict and never raises: a failed install is a
reported reason, not a failed capture.

Contract summary (the full text is plan.md K1-K4 of task 10-30-dbg-tools-autoinstall):
  result  present | installed | failed | skipped | disabled
  reason  - | disabled | marker | no-marker | budget | timeout | network | install-failed |
          not-found-after-install | no-root | no-package-manager | no-pip
The marker is a concurrency lock only: a finished marker never skips an attempt (presence is re-checked every
call), a `started` marker younger than cap_s + 60 s skips (another caller is installing), an older one is reclaimed.

On Linux a `cap-copies` step also runs (plan.md section 16.1 C-PROV, task 11-01-harness-live-capture-hang): when this
process has no CAP_SYS_PTRACE it makes setcap'd copies of gdb / eu-stack / py-spy in `LAIATH_CAP_DIR` (as root, or
through `sudo -n`).  Its reasons: cap-eff (skipped) | copies-no-capbnd | copies-no-new-privs | copies-no-tool |
copies-no-sudo | copies-no-setcap | copies-setcap-failed.  It never writes kernel.yama.ptrace_scope and never runs
`sudo` without `-n`.
"""
import contextlib
import glob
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
from pathlib import Path

LINUX_TOOLS = ("gdb", "eu-stack", "ps", "py-spy")
CAP_COPIES = "cap-copies"
COPY_TOOLS = ("gdb", "eu-stack", "py-spy")
SBIN_DIRS = ("/usr/sbin", "/sbin")  # setcap / getcap live here, often not on a non-root PATH
STALE_MARGIN = 60.0  # a `started` marker older than cap_s + this is a dead claim (the run_capped kill margin)
WINDOWS_TOOLS = ("procdump", "py-spy", "cdb")
APT_PKG = {"gdb": "gdb", "eu-stack": "elfutils", "ps": "procps"}
APT_LISTS = "/var/lib/apt/lists/*_Packages*"
STEP_MAX = {"apt-update": 120, "apt-install": 240, "pip": 120, "procdump": 120, "winget": 240,
            "sudo-probe": 10, "cap-copies": 60}
MIN_STEP = 5.0
COPY_RESERVE = 15.0  # seconds of cap_s kept for the cap-copies step: sudo probe + install/setcap steps (MIN_STEP each)
DEFAULT_PROXY = os.environ.get("LAIATH_DEFAULT_PROXY", "")  # fallback proxy only when explicitly configured via env
OUT_TAIL = 64 * 1024
DEFAULT_CAP = 300.0

_NETWORK = re.compile(
    r"Temporary failure resolving|Temporary failure in name resolution|Could not resolve|"
    r"Failed to establish a new connection|connection error|ProxyError|Cannot connect to proxy|"
    r"Connection refused|Network is unreachable|Name or service not known|URLError|urlopen error|"
    r"getaddrinfo|WinError 10061|WinError 10060|WinError 11001")
_TIMED_OUT = re.compile(r"timed out|deadline \S+ exceeded")
_NO_PIP = re.compile(r"No module named pip")


# ------------------------------------------------------------------ switch, proxy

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


def _enabled(env):
    """K2: unset, empty, 1, on, yes, true (any case) = on; every other value = off."""
    v = env.get("LAIATH_DBG_AUTOINSTALL")
    return v is None or v.strip().lower() in ("", "1", "on", "yes", "true")


def _first(env, names):
    for n in names:
        v = env.get(n)
        if v:
            return v
    return None


def _proxy_env(env):
    """K4: the proxy names mirrored in both cases from whichever is set; {} when no proxy env is set."""
    https = _first(env, ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"))
    http = _first(env, ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"))
    no = _first(env, ("NO_PROXY", "no_proxy"))
    out = {}
    if https:
        out.update(HTTPS_PROXY=https, https_proxy=https)
    if http:
        out.update(HTTP_PROXY=http, http_proxy=http)
    if no:
        out.update(NO_PROXY=no, no_proxy=no)
    return out


def _classify(out, timed_out=False):
    """K4 reason for a failed step: timeout, network or install-failed."""
    out = out or ""
    if timed_out or _TIMED_OUT.search(out):
        return "timeout"
    if _NETWORK.search(out):
        return "network"
    if _NO_PIP.search(out):
        return "no-pip"
    return "install-failed"


def _detail(argv, out):
    last = ""
    for line in (out or "").splitlines():
        if line.strip():
            last = line.strip()
    cmd = " ".join(str(a) for a in argv) if not isinstance(argv, str) else argv
    return ("%s | %s" % (cmd[:80], last[:117]))[:200]


# ------------------------------------------------------------------ bounded process runner

def _tail(f):
    try:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - OUT_TAIL))
        return f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""


def _kill_tree(p):
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            p.kill()
        except OSError:
            pass
    else:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        p.wait(timeout=5)
    except subprocess.SubprocessError:
        pass


def run_capped(argv, env, timeout):
    """Run argv once, stdin closed, in its own process group; kill the whole tree at `timeout`.
    Returns (rc, out, timed_out); `out` is the last 64 KiB of stdout+stderr."""
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    with tempfile.TemporaryFile(dir=_run_tmp()) as f:
        try:
            p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env, **kw)
        except OSError as e:
            return 127, str(e), False
        timed_out = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(p)
        rc = p.returncode
        return (-1 if rc is None else rc), _tail(f), timed_out


# ------------------------------------------------------------------ marker (K3)

def _load_laiath_tmp():
    """The checkout's `.laiath/scripts/laiath_tmp.py`, loaded by path; None when it cannot be imported."""
    try:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".laiath", "scripts", "laiath_tmp.py")
        spec = importlib.util.spec_from_file_location("laiath_tmp_for_autoinstall", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclass-free module, but keep imports inside it resolvable
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


def _marker_dir(env, platform):
    """`<cache root>/dbgtools/autoinstall`; the previous per-platform `laiath-dbgtools` dir is read when the new one is absent."""
    if platform.startswith("win"):
        base = env.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
    else:
        base = env.get("XDG_CACHE_HOME") or os.path.join(env.get("HOME") or os.path.expanduser("~"), ".cache")
    legacy = os.path.join(base, "laiath-dbgtools")
    lt = _load_laiath_tmp()
    if lt is None:
        return os.path.join(legacy, "autoinstall")
    # the injected env wins over the process env (tests and callers pass their own); os.environ is never mutated
    cenv = env if env.get("LAIATH_CACHE_DIR") else None
    try:
        return os.path.join(str(lt.cache_dir("dbgtools", legacy=Path(legacy), env=cenv)), "autoinstall")
    except OSError:  # the new dir cannot be created: hand back its path so the marker step reports `no-marker`
        return os.path.join(str(lt.cache_root(cenv)), "dbgtools", "autoinstall")
    except Exception:
        return os.path.join(legacy, "autoinstall")


def _marker_path(mdir, tool):
    return os.path.join(mdir, tool + ".json")


def _marker_state(path, stale_s):
    """'gone' | 'finished' (any recorded result) | 'live' (a `started` claim younger than stale_s) | 'stale'."""
    try:
        mtime = os.stat(path).st_mtime
    except FileNotFoundError:
        return "gone"
    except OSError:
        return "live"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and data.get("result") != "started":
        return "finished"
    return "stale" if time.time() - mtime > stale_s else "live"


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _claim_marker(mdir, tool, stale_s):
    """Take the lock on <tool>.json: O_EXCL create holding {"result":"started"}. The marker is a lock only: a finished
    marker or a `started` one older than `stale_s` is replaced. 'ok', 'exists' (a live claim) or 'unwritable'."""
    try:
        os.makedirs(mdir, exist_ok=True)
    except OSError:
        return "unwritable"
    path = _marker_path(mdir, tool)
    for _ in range(3):  # at most: create, reclaim a finished/stale file, create again
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if _marker_state(path, stale_s) not in ("finished", "stale"):
                return "exists"
            old = "%s.reclaim.%d.%d" % (path, os.getpid(), threading.get_ident())
            try:
                os.rename(path, old)  # atomic: of several racers one gets the file
            except OSError:
                continue
            if _marker_state(old, stale_s) == "live":  # a racer's fresh claim landed first: put it back
                try:
                    os.link(old, path)
                except OSError:
                    pass
                _remove(old)
                return "exists"
            _remove(old)
            continue
        except OSError:
            return "unwritable"
        try:
            os.write(fd, b'{"result":"started"}')
        except OSError:
            pass
        finally:
            os.close(fd)
        return "ok"
    return "exists"


def _finish_marker(mdir, tool, result, reason, detail, secs):
    """Atomically replace the started file with the final record (best effort)."""
    tmp = _marker_path(mdir, tool) + ".%d.tmp" % os.getpid()
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"result": result, "reason": reason, "detail": detail, "secs": round(secs, 1)}, f)
        os.replace(tmp, _marker_path(mdir, tool))
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _release_marker(mdir, tool):
    """Remove a started file this call created (a claim release, never a recorded marker)."""
    try:
        os.remove(_marker_path(mdir, tool))
    except OSError:
        pass


# ------------------------------------------------------------------ presence (K1) and re-resolve (K4)

def _present(tool, which, platform):
    if platform.startswith("win"):
        return which(tool) is not None
    import capture_linux
    if tool == "gdb":
        return bool(capture_linux._find_gdb(which))
    if tool == "ps":
        return bool(which("ps"))
    return bool(which(tool)) or os.path.isfile(os.path.join(capture_linux._cap_dir(), tool))


def _resolve_after(tool, which, platform):
    """Re-resolve after an install step; on Windows the WinDbg appx lookup is cached, so clear it for cdb."""
    if platform.startswith("win") and tool == "cdb":
        import capture_windows
        try:
            capture_windows._appx_windbg_dirs.cache_clear()
        except AttributeError:
            pass
    return _present(tool, which, platform)


def _step_timeout(step_max, cap_s, elapsed):
    """K2: min(step_max, cap - elapsed); None (do not start) when fewer than 5 s remain."""
    rem = cap_s - elapsed
    if rem < MIN_STEP:
        return None
    return min(step_max, rem)


# ------------------------------------------------------------------ state shared by the OS branches

_UNSET = object()


class _State:
    def __init__(self, cap_s, platform, runner, clock, env, which, euid):
        self.cap_s = float(cap_s)
        self.platform = platform
        self.runner = runner
        self.clock = clock
        self.env = env
        self.which = which
        self.euid = euid
        self.t0 = clock()
        self._mdir = None
        self.tools = {}
        self.claimed = set()
        self._pip_ok = None
        self.prefix = []      # argv prefix of a privileged command ([] root, ["sudo", "-n"]), set by _privilege
        self.priv = _UNSET
        self.reserve = 0.0    # seconds of cap_s held back from the tool installs for the cap-copies step

    @property
    def mdir(self):
        """The marker dir, resolved on first use (resolving may create the cache root; a disabled run never needs it)."""
        if self._mdir is None:
            self._mdir = _marker_dir(self.env, self.platform)
        return self._mdir

    def elapsed(self):
        return self.clock() - self.t0

    def step_timeout(self, key):
        return _step_timeout(STEP_MAX[key], self.cap_s - self.reserve, self.elapsed())

    def set(self, tool, result, reason="-", detail="", secs=0.0):
        self.tools[tool] = {"result": result, "reason": reason, "detail": (detail or "")[:200],
                            "secs": round(secs, 1)}

    def child_env(self, **extra):
        e = dict(self.env)
        proxy = _proxy_env(self.env)
        if not proxy and DEFAULT_PROXY and not self.platform.startswith("win"):
            proxy = _proxy_env({"HTTPS_PROXY": DEFAULT_PROXY, "HTTP_PROXY": DEFAULT_PROXY})
        e.update(proxy)
        e.update(extra)
        return e

    def run(self, argv, env, timeout):
        return self.runner(argv, env, timeout)

    def claim(self, tool):
        """True when this call owns the install of `tool`; otherwise the result is already set."""
        c = _claim_marker(self.mdir, tool, self.cap_s + STALE_MARGIN)
        if c == "ok":
            self.claimed.add(tool)
            return True
        if c == "exists":
            self.set(tool, "skipped", "marker", _marker_path(self.mdir, tool))
        else:
            self.set(tool, "failed", "no-marker", self.mdir)
        return False

    def finish(self, tool, result, reason, detail, secs):
        if tool in self.claimed:
            _finish_marker(self.mdir, tool, result, reason, detail, secs)
            self.claimed.discard(tool)
        self.set(tool, result, reason, detail, secs)

    def release(self, tools, reason="budget"):
        for t in tools:
            if t in self.claimed:
                _release_marker(self.mdir, t)
                self.claimed.discard(t)
            self.set(t, "failed", reason, "fewer than %g s of the install cap left" % MIN_STEP)

    def guard(self, tools, fn):
        """Run fn(); an unexpected exception fails the unfinished tools as install-failed."""
        try:
            fn()
        except Exception as e:  # ensure never raises
            for t in tools:
                if t in self.claimed or t not in self.tools:
                    self.finish(t, "failed", "install-failed", "%s: %s" % (type(e).__name__, e), 0.0)

    def marker_held(self, tool):
        """True while another caller holds a live `started` claim on `tool` (a finished marker is not a hold)."""
        return _marker_state(_marker_path(self.mdir, tool), self.cap_s + STALE_MARGIN) == "live"

    def pip_ok(self):
        """True/False once `pip --version` ran (inside the cap); None when fewer than 5 s remain (not checked)."""
        if self._pip_ok is None:
            to = _step_timeout(30, self.cap_s - self.reserve, self.elapsed())
            if to is None:
                return None
            rc, _out, tf = self.run([sys.executable, "-m", "pip", "--version"], self.child_env(), to)
            self._pip_ok = (rc == 0 and not tf)
        return self._pip_ok

    def finish_run(self, tool, argv, rc, out, timed_out, secs):
        """Final record for a step that ran: failure reason, or re-resolve."""
        if timed_out or rc != 0:
            self.finish(tool, "failed", _classify(out, timed_out), _detail(argv, out), secs)
        elif _resolve_after(tool, self.which, self.platform):
            self.finish(tool, "installed", "-", "", secs)
        else:
            self.finish(tool, "failed", "not-found-after-install", _detail(argv, out), secs)


# ------------------------------------------------------------------ Linux

def _apt_argv(st, argv):
    """The apt argv, under `sudo -n env <proxy vars> ...` when the privilege is sudo (sudo resets the environment)."""
    if not st.prefix:
        return argv
    kv = dict(_proxy_env(st.env), DEBIAN_FRONTEND="noninteractive")
    return st.prefix + ["env"] + ["%s=%s" % (k, kv[k]) for k in sorted(kv)] + argv


def _apt_steps(st, owned, pkgs, fail=None):
    """apt-get update (when no package lists exist) then install of `pkgs`, inside the cap.
    Returns None when the owned tools are already finished/released (budget or update failure), otherwise
    (argv, rc, out, timed_out, secs) of the install step. `fail(argv, out, timed_out, secs)`, when given,
    records a failed update instead of the per-tool failure."""
    opts = ["-o", "Acquire::Retries=0", "-o", "Acquire::http::Timeout=30", "-o", "Acquire::https::Timeout=30"]
    env = st.child_env(DEBIAN_FRONTEND="noninteractive")
    t_start = st.clock()
    upd_net = ""
    if not glob.glob(APT_LISTS):
        to = st.step_timeout("apt-update")
        if to is None:
            st.release(owned)
            return None
        argv = _apt_argv(st, ["apt-get"] + opts + ["update"])
        rc, out, tf = st.run(argv, env, to)
        if tf or rc != 0:
            secs = st.clock() - t_start
            if fail:
                fail(argv, out, tf, secs)
            else:
                for t in owned:
                    st.finish(t, "failed", _classify(out, tf), _detail(argv, out), secs)
            return None
        # apt-get update exits 0 when every index fetch failed (W: Failed to fetch ... Temporary failure
        # resolving); the install then fails with "no installation candidate", so keep the update's network
        # lines for classifying a failed install.
        upd_net = "\n".join(l for l in (out or "").splitlines() if _NETWORK.search(l))
    to = st.step_timeout("apt-install")
    if to is None:
        st.release(owned)
        return None
    argv = _apt_argv(st, ["apt-get"] + opts + ["install", "-y", "--no-install-recommends"] + pkgs)
    rc, out, tf = st.run(argv, env, to)
    if upd_net and rc != 0 and not tf:
        out = upd_net + "\n" + (out or "")
    return argv, rc, out, tf, st.clock() - t_start


def _linux_apt(st, batch, need_pip):
    """Root: ONE apt-get install for the batch (plus update when no package lists exist)."""
    owned = [t for t in batch if st.claim(t)]
    if not owned:
        return
    pkgs = [APT_PKG[t] for t in owned] + (["python3-pip"] if need_pip else [])
    res = _apt_steps(st, owned, pkgs)
    if res is None:
        return
    argv, rc, out, tf, secs = res
    for t in owned:
        st.finish_run(t, argv, rc, out, tf, secs)


def _apt_pip_only(st):
    """Root, py-spy the only missing tool, pip unusable: apt-get install python3-pip under the py-spy claim (K4).
    True when apt succeeded and the py-spy claim is still held; otherwise py-spy's result is already set."""
    if not st.claim("py-spy"):
        return False
    res = _apt_steps(st, ["py-spy"], ["python3-pip"])
    if res is None:
        return False
    argv, rc, out, tf, secs = res
    if tf or rc != 0:
        st.finish("py-spy", "failed", _classify(out, tf), _detail(argv, out), secs)
        return False
    return True


def _pip_pyspy(st, claimed=False):
    """py-spy through pip --user, root or not (K4). `claimed`: the py-spy marker was claimed by the caller."""
    if not claimed and not st.claim("py-spy"):
        return
    ok = st.pip_ok()
    if ok is None:
        st.release(["py-spy"])
        return
    if not ok:
        st.claimed.discard("py-spy")
        _release_marker(st.mdir, "py-spy")
        st.set("py-spy", "failed", "no-pip", "%s -m pip --version failed" % sys.executable)
        return
    to = st.step_timeout("pip")
    if to is None:
        st.release(["py-spy"])
        return
    argv = [sys.executable, "-m", "pip", "install", "-vv", "--user", "--retries", "0", "--timeout", "30",
            "--disable-pip-version-check", "--no-warn-script-location", "py-spy"]
    t_start = st.clock()
    rc, out, tf = st.run(argv, st.child_env(PIP_BREAK_SYSTEM_PACKAGES="1"), to)
    st.finish_run("py-spy", argv, rc, out, tf, st.clock() - t_start)


def _py_spy_after_apt_pip(st):
    """Root with an empty batch: python3-pip first when pip is unusable, then the pip --user py-spy step."""
    if st.marker_held("py-spy") or st.pip_ok() is not False or not st.which("apt-get"):
        _pip_pyspy(st)
        return
    if _apt_pip_only(st):
        st._pip_ok = None  # python3-pip may have just been installed: re-check once
        _pip_pyspy(st, claimed=True)


def _euid(st):
    return st.euid if st.euid is not None else getattr(os, "geteuid", lambda: -1)()


def _privilege(st):
    """Argv prefix for a privileged command: [] as root, ["sudo", "-n"] when `sudo -n true` succeeds, else None.
    The probe runs once per ensure() and never prompts (-n)."""
    if st.priv is _UNSET:
        if _euid(st) == 0:
            st.priv = []
        elif not st.which("sudo"):
            st.priv = None
        else:
            to = st.step_timeout("sudo-probe")
            if to is None:
                return None
            rc, _out, tf = st.run(["sudo", "-n", "true"], st.child_env(), to)
            st.priv = ["sudo", "-n"] if (rc == 0 and not tf) else None
    st.prefix = st.priv or []
    return st.priv


def _linux(st, missing):
    euid = _euid(st)
    batch = [t for t in ("gdb", "eu-stack", "ps") if t in missing]
    if batch:
        if _privilege(st) is None:
            for t in batch:
                st.set(t, "failed", "no-root", "needs root or passwordless sudo to install system packages "
                       "(euid %s)" % euid)
        elif not st.which("apt-get"):
            for t in batch:
                st.set(t, "failed", "no-package-manager", "apt-get not on PATH")
        else:
            def go():
                need_pip = False
                if "py-spy" in missing and not st.marker_held("py-spy"):
                    need_pip = st.pip_ok() is False
                _linux_apt(st, batch, need_pip)
                if need_pip:
                    st._pip_ok = None  # python3-pip may have just been installed: re-check once
            st.guard(batch, go)
    if "py-spy" in missing:
        if euid == 0 and not batch:
            st.guard(["py-spy"], lambda: _py_spy_after_apt_pip(st))
        else:
            st.guard(["py-spy"], lambda: _pip_pyspy(st))


# ------------------------------------------------------------------ cap-copies (C-PROV)

def _cmd(st, name):
    """`name` when it resolves on PATH, else its path under /usr/sbin or /sbin, else None."""
    if st.which(name):
        return name
    for d in SBIN_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def _copy_sources(st):
    """{tool: path} of the stack tools found on PATH (the sources of the copies)."""
    out = {}
    for t in COPY_TOOLS:
        p = (st.which("gdb") or st.which("gdb-oneapi")) if t == "gdb" else st.which(t)
        if p:
            out[t] = p
    return out


def _copy_has_cap(st, getcap, path):
    """True when the copy exists and `getcap` shows cap_sys_ptrace on it (False when it cannot be checked)."""
    if not getcap or not os.path.isfile(path):
        return False
    to = st.step_timeout("cap-copies")
    if to is None:
        return False
    rc, out, tf = st.run([getcap, path], st.child_env(), to)
    return rc == 0 and not tf and "cap_sys_ptrace" in (out or "")


def _cap_copies(st):
    """C-PROV: setcap'd copies of the stack tools in the cap dir, so a non-root process without CAP_SYS_PTRACE can
    attach (capture_linux.preflight mode cap-copies). Order of checks and reasons: plan.md section 16.1."""
    import capture_linux
    t_start = st.clock()
    cap_eff, cap_bnd, nnp = capture_linux.proc_status()
    if cap_eff:
        st.set(CAP_COPIES, "skipped", "cap-eff", "CapEff has CAP_SYS_PTRACE: no copies needed")
        return
    if not cap_bnd:
        st.set(CAP_COPIES, "failed", "copies-no-capbnd", "CapBnd lacks CAP_SYS_PTRACE: setcap copies cannot attach")
        return
    if nnp:
        st.set(CAP_COPIES, "failed", "copies-no-new-privs", "NoNewPrivs=1: file capabilities are ignored")
        return
    srcs = _copy_sources(st)
    if not srcs:
        st.set(CAP_COPIES, "failed", "copies-no-tool", "none of gdb, eu-stack, py-spy is on PATH")
        return
    cap_dir = capture_linux._cap_dir()
    getcap = _cmd(st, "getcap")
    todo = [t for t in srcs if not _copy_has_cap(st, getcap, os.path.join(cap_dir, t))]
    if not todo:
        st.set(CAP_COPIES, "present", "-", "every copy in %s has cap_sys_ptrace" % cap_dir)
        return
    if not st.claim(CAP_COPIES):
        return
    prefix = _privilege(st)
    if prefix is None:
        st.finish(CAP_COPIES, "failed", "copies-no-sudo",
                  "euid %s and `sudo -n true` did not succeed" % _euid(st), st.clock() - t_start)
        return

    def nosetcap(argv, out, tf, secs):
        st.finish(CAP_COPIES, "failed", "copies-no-setcap", "apt libcap2-bin: " + _detail(argv, out), secs)

    setcap = _cmd(st, "setcap")
    if setcap is None:
        if not st.which("apt-get"):
            st.finish(CAP_COPIES, "failed", "copies-no-setcap", "setcap not found and apt-get not on PATH",
                      st.clock() - t_start)
            return
        res = _apt_steps(st, [CAP_COPIES], ["libcap2-bin"], nosetcap)
        if res is None:
            return
        argv, rc, out, tf, secs = res
        setcap = _cmd(st, "setcap") if (rc == 0 and not tf) else None
        if setcap is None:
            st.finish(CAP_COPIES, "failed", "copies-no-setcap", "apt libcap2-bin: " + _detail(argv, out), secs)
            return
    steps = [prefix + ["install", "-d", "-m0755", cap_dir]]
    for t in todo:
        dst = os.path.join(cap_dir, t)
        steps.append(prefix + ["install", "-m0755", srcs[t], dst])
        steps.append(prefix + [setcap, "cap_sys_ptrace+ep", dst])
    for argv in steps:
        to = st.step_timeout("cap-copies")
        if to is None:
            st.release([CAP_COPIES])
            return
        rc, out, tf = st.run(argv, st.child_env(), to)
        if tf or rc != 0:
            st.finish(CAP_COPIES, "failed", "copies-setcap-failed", _detail(argv, out), st.clock() - t_start)
            return
    st.finish(CAP_COPIES, "installed", "-", "%s: %s" % (cap_dir, " ".join(todo)), st.clock() - t_start)


# ------------------------------------------------------------------ Windows

@contextlib.contextmanager
def _patched_environ(env, proxy):
    """urllib reads os.environ in-process: add the mirrored names that are unset, restore afterwards."""
    if env is not os.environ or not proxy:
        yield
        return
    added = [k for k in proxy if k not in os.environ]
    for k in added:
        os.environ[k] = proxy[k]
    try:
        yield
    finally:
        for k in added:
            os.environ.pop(k, None)


def _win_tool(st, tool):
    if not st.claim(tool):
        return
    to = st.step_timeout("procdump" if tool == "procdump" else "pip" if tool == "py-spy" else "winget")
    if to is None:
        st.release([tool])
        return
    import install_tools_windows as itw
    cenv = st.child_env()
    calls = []

    def rn(argv, env=None, timeout=None, **_kw):
        t = to if timeout is None else min(timeout, to)
        res = st.run(argv, cenv, t)  # the mirrored proxy env, whatever env the installer passed
        calls.append((argv,) + tuple(res))
        return res

    err = None
    t_start = st.clock()
    try:
        with _patched_environ(st.env, _proxy_env(st.env)):
            if tool == "procdump":
                itw.install_procdump(timeout=to)
            elif tool == "py-spy":
                itw.install_pyspy(timeout=to, runner=rn)
            else:
                itw.install_cdb(timeout=to, runner=rn, proxy=_proxy_env(st.env).get("HTTPS_PROXY"))
    except Exception as e:  # DownloadFailed, OSError, ...
        err = str(e)
    secs = st.clock() - t_start
    found = _resolve_after(tool, st.which, st.platform)
    if err is not None:
        st.finish(tool, "failed", _classify(err), ("%s | %s" % (tool, err.splitlines()[-1] if err else ""))[:200],
                  secs)
        return
    for argv, rc, out, tf in calls:
        if tf or rc != 0:
            st.finish(tool, "failed", _classify(out, tf), _detail(argv, out), secs)
            return
    if found:
        st.finish(tool, "installed", "-", "", secs)
    else:
        st.finish(tool, "failed", "not-found-after-install", tool + " not resolvable after the install", secs)


def _windows(st, missing):
    for t in WINDOWS_TOOLS:
        if t in missing:
            st.guard([t], lambda t=t: _win_tool(st, t))


# ------------------------------------------------------------------ entry

def _default_which(platform):
    if platform.startswith("win"):
        import capture_windows
        return capture_windows.resolve_tool
    import capture_linux
    return getattr(capture_linux, "_which", shutil.which)


def _copy_reserve(st, enabled):
    """COPY_RESERVE (at most half the cap) when the cap-copies step will need to run (autoinstall on, no
    CAP_SYS_PTRACE in CapEff), so a slow or unreachable network install cannot use up the cap before it; else 0."""
    if not enabled:
        return 0.0
    try:
        import capture_linux
        if capture_linux.proc_status()[0]:
            return 0.0
    except Exception:  # noqa: BLE001 - the reserve is advisory
        return 0.0
    return min(COPY_RESERVE, st.cap_s / 2.0)


def ensure(cap_s, *, platform=None, runner=None, clock=time.monotonic, env=None, which=None, euid=None):
    """Install what is missing; returns {"enabled", "cap_s", "elapsed_s", "tools": {tool: {...}}} (K1)."""
    platform = platform or sys.platform
    env = os.environ if env is None else env
    runner = runner or run_capped
    enabled = _enabled(env)
    result = {"enabled": enabled, "cap_s": float(cap_s), "elapsed_s": 0.0, "tools": {}}
    order = WINDOWS_TOOLS if platform.startswith("win") else LINUX_TOOLS
    st = _State(cap_s, platform, runner, clock, env, which, euid)
    try:
        st.which = which or _default_which(platform)
        missing = []
        for t in order:
            if _present(t, st.which, platform):
                st.set(t, "present")
            else:
                missing.append(t)
        if missing and not enabled:
            for t in missing:
                st.set(t, "disabled", "disabled")
        elif missing and platform.startswith("win"):
            _windows(st, missing)
        elif missing:
            st.reserve = _copy_reserve(st, enabled)
            _linux(st, missing)
            st.reserve = 0.0
    except Exception as e:  # ensure never raises
        for t in order:
            if t not in st.tools:
                st.set(t, "failed", "install-failed", "%s: %s" % (type(e).__name__, e))
    if not platform.startswith("win"):
        if not enabled:
            st.set(CAP_COPIES, "disabled", "disabled")
        else:
            st.guard([CAP_COPIES], lambda: _cap_copies(st))
        order = order + (CAP_COPIES,)
    result["tools"] = {t: st.tools[t] for t in order if t in st.tools}
    result["elapsed_s"] = clock() - st.t0
    return result
