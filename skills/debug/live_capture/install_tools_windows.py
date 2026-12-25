#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Install (user scope, no admin) the Windows tools the live-capture skill needs.

  procdump64  Sysinternals zip -> %LOCALAPPDATA%\\laiath-dbgtools\\
  cdb         existing WinDbg package / Windows SDK Debuggers, else
              `winget install Microsoft.WinDbg --scope user`
  py-spy      `python -m pip install --user py-spy`, plus a CPython that py-spy
              can read when the default python is too new (probed, not guessed)

Default action is install; `--check` only reports (no download, no install).
Prints one `TOOLS cdb=<path|missing> procdump=<path|missing> pyspy=<path|missing>
pyspy_test_py=<path|default>` line. Exit 0 only when all three tools resolve.
Install is required, not best-effort: a failed step (procdump download, pip,
winget, or a tool still missing afterwards) prints one
  RC_FAIL capture-tools: <step> failed (install https_proxy=<url|unset>) ...
line on stderr and exits 1 (no retry loop; a failed download also prints the URL).

Proxy (for this install only): --http-proxy URL / --https-proxy URL set it in
this process's env, so only urllib (procdump), the pip child and winget's
--proxy (when its admin setting allows) see it; the user/machine environment,
WinHTTP and Internet Settings are never changed. Without the flags the
inherited HTTP(S)_PROXY applies; --direct drops it and sets NO_PROXY=* so the
Internet Settings proxy is bypassed too (winget keeps the system proxy).

By hand (Git Bash or cmd, from the repo root):
  python skills/debug/live_capture/install_tools_windows.py --https-proxy http://<proxy-host>:<port> --http-proxy http://<proxy-host>:<port>
  python skills/debug/live_capture/install_tools_windows.py --direct
  python skills/debug/live_capture/install_tools_windows.py            (inherited proxy env)
  python skills/debug/live_capture/install_tools_windows.py --check    (report only)
Tool resolution order (plan.md C3): env LAIATH_CDB / LAIATH_PROCDUMP /
LAIATH_PYSPY, PATH, %LOCALAPPDATA%\\laiath-dbgtools, the WinDbg package dir.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

PROCDUMP_URL = "https://download.sysinternals.com/files/Procdump.zip"
FALLBACK_PY_WINGET = "Python.Python.3.12"
FALLBACK_PY_VERSIONS = ("3.13", "3.12", "3.11")
LOCALAPPDATA = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
TOOLDIR = os.path.join(LOCALAPPDATA, "laiath-dbgtools")
_clock = time.monotonic


class DownloadFailed(Exception):
    pass


def _env_path(name):
    p = os.environ.get(name)
    return p if p and os.path.isfile(p) else None


def _windbg_dirs():
    dirs = []
    # Windows SDK debuggers
    for root in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if root:
            dirs.append(os.path.join(root, "Windows Kits", "10", "Debuggers", "x64"))
    # WinDbg MSIX package dirs (readable only sometimes), and the per-user alias dir
    for root in (os.environ.get("ProgramFiles"), r"C:\Program Files"):
        if root:
            dirs += glob.glob(os.path.join(root, "WindowsApps", "Microsoft.WinDbg_*", "amd64"))
    dirs.append(os.path.join(LOCALAPPDATA, "Microsoft", "WindowsApps"))
    # InstallLocation from the appx database (works without reading WindowsApps)
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-AppxPackage Microsoft.WinDbg* | Select-Object -ExpandProperty InstallLocation)"],
            capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            line = line.strip()
            if line:
                dirs += [os.path.join(line, "amd64"), line]
    except Exception:
        pass
    return dirs


def resolve_cdb():
    p = _env_path("LAIATH_CDB") or shutil.which("cdb")
    if p:
        return p
    p = os.path.join(TOOLDIR, "cdb.exe")
    if os.path.isfile(p):
        return p
    for d in _windbg_dirs():
        p = os.path.join(d, "cdb.exe")
        if os.path.isfile(p):
            return p
    return None


def resolve_procdump():
    p = _env_path("LAIATH_PROCDUMP") or shutil.which("procdump64") or shutil.which("procdump")
    if p:
        return p
    p = os.path.join(TOOLDIR, "procdump64.exe")
    return p if os.path.isfile(p) else None


def resolve_pyspy():
    p = _env_path("LAIATH_PYSPY") or shutil.which("py-spy")
    if p:
        return p
    p = os.path.join(TOOLDIR, "py-spy.exe")
    if os.path.isfile(p):
        return p
    scripts = [os.path.join(os.path.dirname(sys.executable), "Scripts", "py-spy.exe")]
    scripts += glob.glob(os.path.join(os.environ.get("APPDATA", ""), "Python", "Python*", "Scripts", "py-spy.exe"))
    for s in scripts:
        if os.path.isfile(s):
            return s
    return None


def _run(cmd, **kw):
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


def _tooldir():
    """Tool dir from LOCALAPPDATA at call time (RT-13: never the import-time TOOLDIR)."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
    return os.path.join(base, "laiath-dbgtools")


def install_procdump(timeout=None, tooldir=None):
    """Download Procdump.zip and extract it into tooldir (default: <LOCALAPPDATA>/laiath-dbgtools).

    `timeout` (seconds, None = unbounded as before) is a wall deadline for the download; urlopen uses the
    default opener, so HTTPS_PROXY / no_proxy from the environment apply. Each member is written to
    `<name>.part` then os.replace()d, so a kill never leaves a truncated exe at its final path.
    """
    tooldir = tooldir or _tooldir()
    os.makedirs(tooldir, exist_ok=True)
    deadline = None if timeout is None else _clock() + timeout
    open_timeout = 120 if timeout is None else max(1, min(120, timeout))
    scratch = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                           ".laiath", "tmp", "dbgtools-download")  # download scratch: <repo root>/.laiath/tmp
    os.makedirs(scratch, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="procdump_", dir=scratch)
    zpath = os.path.join(tmp, "Procdump.zip")
    try:
        try:
            with urllib.request.urlopen(PROCDUMP_URL, timeout=open_timeout) as r, open(zpath, "wb") as f:
                while True:
                    if deadline is not None and _clock() >= deadline:
                        raise TimeoutError("deadline %ss exceeded" % timeout)
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
        except Exception as e:
            raise DownloadFailed("%s (%s)" % (PROCDUMP_URL, e))
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if n.lower() in ("procdump64.exe", "procdump.exe", "eula.txt"):
                    dst_path = os.path.join(tooldir, os.path.basename(n))
                    part = dst_path + ".part"
                    try:
                        with z.open(n) as src, open(part, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        os.replace(part, dst_path)
                    except BaseException:
                        try:
                            os.remove(part)
                        except OSError:
                            pass
                        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _winget_proxy_allowed(timeout=None):
    """True when `winget settings export` shows adminSettings.ProxyCommandLineOptions == true."""
    try:
        r = subprocess.run(["winget", "settings", "export"], capture_output=True, text=True,
                           timeout=15 if timeout is None else max(1, min(15, timeout)))
        if r.returncode != 0:
            return False
        for line in (r.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("{"):
                admin = json.loads(line).get("adminSettings") or {}
                return admin.get("ProxyCommandLineOptions") is True
    except Exception:
        pass
    return False


def install_cdb(timeout=None, runner=None, proxy=None):
    """winget install Microsoft.WinDbg (user scope). With `runner(argv, env, timeout) -> (rc, out, timed_out)`
    the command goes through it and its result is returned. `--proxy <proxy>` is added only when `proxy` is
    given and winget's admin setting ProxyCommandLineOptions is enabled; otherwise winget uses the system proxy."""
    argv = ["winget", "install", "--id", "Microsoft.WinDbg", "--scope", "user", "--exact",
            "--accept-package-agreements", "--accept-source-agreements", "--disable-interactivity"]
    if proxy:
        t0 = _clock()
        if _winget_proxy_allowed(timeout):
            argv += ["--proxy", proxy]
        if timeout is not None:
            timeout = max(1, timeout - (_clock() - t0))
    if runner is None:
        return _run(argv)  # CompletedProcess: the CLI checks its returncode
    return runner(argv, dict(os.environ), timeout)


def install_pyspy(timeout=None, runner=None):
    """pip install --user py-spy. With `runner(argv, env, timeout) -> (rc, out, timed_out)` the bounded form
    (-vv, no retries, 30 s socket timeout) goes through it and its result is returned. No --proxy: pip reads the
    proxy environment itself."""
    argv = [sys.executable, "-m", "pip", "install", "--user", "py-spy"]
    if runner is None:
        return _run(argv)  # CompletedProcess: the CLI checks its returncode
    argv = [sys.executable, "-m", "pip", "install", "-vv", "--user", "--retries", "0", "--timeout", "30",
            "--disable-pip-version-check", "py-spy"]
    return runner(argv, dict(os.environ), timeout)


def pyspy_can_read(pyspy, py):
    """Start a sleeping child under `py` and `py-spy dump` it. True when the dump shows stacks."""
    child = subprocess.Popen([py, "-c", "import time\nwhile True: time.sleep(0.2)"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import time
        time.sleep(1.5)
        r = subprocess.run([pyspy, "dump", "--pid", str(child.pid)],
                           capture_output=True, text=True, timeout=60)
        text = (r.stdout or "") + (r.stderr or "")
        return r.returncode == 0 and "Thread" in text and "Error" not in text.split("Thread")[0]
    except Exception:
        return False
    finally:
        child.kill()
        child.wait()


def _py_launcher_paths():
    """Absolute python.exe paths of installed CPythons from the py launcher / well-known user dirs."""
    found = []
    for v in FALLBACK_PY_VERSIONS:
        try:
            r = subprocess.run(["py", "-" + v, "-c", "import sys;print(sys.executable)"],
                               capture_output=True, text=True, timeout=30)
            p = r.stdout.strip()
            if r.returncode == 0 and os.path.isfile(p):
                found.append(p)
        except Exception:
            pass
        flat = v.replace(".", "")
        p = os.path.join(LOCALAPPDATA, "Programs", "Python", "Python" + flat, "python.exe")
        if os.path.isfile(p) and p not in found:
            found.append(p)
    return found


def resolve_pyspy_test_py(pyspy, install):
    """Return a python path py-spy can read, or None meaning the default python works / nothing works."""
    if not pyspy:
        return "default"
    if pyspy_can_read(pyspy, sys.executable):
        return "default"
    for p in _py_launcher_paths():
        if pyspy_can_read(pyspy, p):
            return p
    if not install:
        return None
    _run(["winget", "install", "--id", FALLBACK_PY_WINGET, "--scope", "user", "--exact",
          "--accept-package-agreements", "--accept-source-agreements", "--disable-interactivity"])
    for p in _py_launcher_paths():
        if pyspy_can_read(pyspy, p):
            return p
    return None


def report(cdb, procdump, pyspy, test_py):
    if test_py and test_py != "default":
        print("LAIATH_PYSPY_TEST_PY=" + test_py)
    print("TOOLS cdb=%s procdump=%s pyspy=%s pyspy_test_py=%s" % (
        cdb or "missing", procdump or "missing", pyspy or "missing", test_py or "default"))
    ok = bool(cdb and procdump and pyspy)
    return 0 if ok else 1


PROXY_NAMES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


def apply_proxy_args(http_proxy=None, https_proxy=None, direct=False):
    """Set the install proxy in THIS process's env only (children inherit it); returns the proxy for winget or None.

    --direct drops every proxy name and sets NO_PROXY=* so urllib/pip also skip the Internet Settings proxy."""
    if direct:
        for n in PROXY_NAMES:
            os.environ.pop(n, None)
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
        return None
    if http_proxy:
        os.environ["HTTP_PROXY"] = os.environ["http_proxy"] = http_proxy
    if https_proxy:
        os.environ["HTTPS_PROXY"] = os.environ["https_proxy"] = https_proxy
    return https_proxy or http_proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or None


def rc_fail(step):
    px = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "unset"
    print("RC_FAIL capture-tools: %s failed (install https_proxy=%s); this host must reach "
          "download.sysinternals.com, PyPI and winget through that proxy" % (step, px), file=sys.stderr, flush=True)
    return 1


def _failed(res):
    return res is not None and getattr(res, "returncode", 0) != 0


def install_missing(proxy=None):
    """Install every missing tool in order; returns None on success, else the failed step's name."""
    steps = (
        ("procdump download", resolve_procdump, install_procdump),
        ("pip install py-spy", resolve_pyspy, install_pyspy),
        ("winget install Microsoft.WinDbg", resolve_cdb, lambda: install_cdb(proxy=proxy)),
    )
    for step, resolve, install in steps:
        if resolve():
            continue
        try:
            res = install()
        except DownloadFailed as e:
            print("DOWNLOAD-FAILED %s" % e, file=sys.stderr)
            return step
        except Exception as e:
            print("INSTALL-ERROR %s: %s" % (step, e), file=sys.stderr)
            return step
        if _failed(res):
            return step
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report only; no download or install")
    ap.add_argument("--http-proxy", metavar="URL", help="proxy for this install's http downloads only")
    ap.add_argument("--https-proxy", metavar="URL", help="proxy for this install's https downloads only")
    ap.add_argument("--direct", action="store_true", help="ignore any inherited proxy; download directly")
    args = ap.parse_args(argv)
    if args.direct and (args.http_proxy or args.https_proxy):
        ap.error("--direct excludes --http-proxy/--https-proxy")
    if sys.platform != "win32":
        print("install_tools_windows.py: Windows only", file=sys.stderr)
        return 2

    if not args.check:
        step = install_missing(apply_proxy_args(args.http_proxy, args.https_proxy, args.direct))
        if step:
            return rc_fail(step)

    cdb, procdump, pyspy = resolve_cdb(), resolve_procdump(), resolve_pyspy()
    test_py = resolve_pyspy_test_py(pyspy, install=not args.check)
    rc = report(cdb, procdump, pyspy, test_py)
    if rc and not args.check:
        return rc_fail("post-install check (cdb/procdump/py-spy resolve)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
