# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Launch the local harness monitor server (scripts/local_monitor.py, in this skill) and print its URL. Stdlib only."""
import argparse
import contextlib
import csv
import importlib.util
import json
import os
import re
import signal
import socket
import ssl
import subprocess
import sys
import time
import datetime
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_PORT = 18799
MAX_TRIES = 20
LOCK_STALE_S = 60
SESSION_ENV = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")  # same order as collect._local_sid
MONITOR = Path(__file__).resolve().parent / "scripts" / "local_monitor.py"
REPO = Path(__file__).resolve().parents[3]


def _clean_host(host="127.0.0.1"):
    return (host or "127.0.0.1").strip("[]")


def _probe_host(host="127.0.0.1"):
    h = _clean_host(host)
    if h in ("0.0.0.0", ""):
        return "127.0.0.1"
    if h == "::":
        return "::1"
    return h


def _url_host(host="127.0.0.1"):
    h = _clean_host(host)
    return f"[{h}]" if ":" in h else h


def port_free(port, host="127.0.0.1"):
    bind_host = _clean_host(host)
    fam = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(fam, socket.SOCK_STREAM) as s:
        try:
            s.bind((bind_host, port))
        except OSError:
            return False
    return True


def pick_port(requested=None, start=DEFAULT_PORT, tries=MAX_TRIES, host="127.0.0.1"):
    if requested is not None:
        if requested != 0 and not port_free(requested, host):
            raise SystemExit(f"port {requested} is busy; choose another --port or omit it to auto-pick")
        return requested
    for p in range(start, start + tries):
        if port_free(p, host):
            return p
    raise SystemExit(f"no free port in {start}..{start + tries - 1}; pass --port")


def _last_error_line(log, offset=0):
    """The last `error:` line the child wrote to `log` after `offset` (the real cause of a refusal), or None."""
    try:
        with open(log, "rb") as fh:
            fh.seek(offset)
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    hits = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("error:")]
    return hits[-1] if hits else None


def _is_loopback(host):
    h = _clean_host(host).lower()
    if h == "localhost":
        return True
    import ipaddress
    try:
        return ipaddress.ip_address(h.split("%")[0]).is_loopback  # a name such as 127.example.com is not loopback
    except ValueError:
        return False


def lan_approved(d_id):
    """True when decision `d_id` is an escalated record the user answered with an approval (the ledger decide.py reads)."""
    try:
        spec = importlib.util.spec_from_file_location("_decide_cli", REPO / ".laiath" / "scripts" / "decide.py")
        decide = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("_decide_cli", decide)
        spec.loader.exec_module(decide)
        lib = decide.load_lib()
        root = decide.get_root(lib, None)
        rows = lib.effective_ledger(lib.read_jsonl(lib.ledger_path(root)))
    except Exception:
        return False
    d_id = (d_id or "").strip().lower()
    for r in rows:
        d = r.get("decision") or {}
        if str(d.get("id")).lower() != d_id or not d.get("escalated_to_user") or d.get("resolved_by") != "user":
            continue
        # only an authorization question about the monitor counts, never another approved record
        if d.get("user_only_reason") != "authorization" or "monitor" not in str(d.get("subject") or "").lower():
            continue
        ans = str(d.get("user_answer") or "").strip().lower()
        if ans.startswith(("allow", "approve", "yes")) and not re.search(r"cancel|decline|skip|no\b|deny", ans):
            return True
    return False


def make_self_signed(repo, host):
    """Write a throwaway 24 h certificate and key under <repo>/.laiath/tmp/monitor-tls/ and return (cert, key) paths."""
    out = Path(repo) / ".laiath" / "tmp" / "monitor-tls"
    out.mkdir(parents=True, exist_ok=True)
    cert, key = out / "monitor-selfsigned.pem", out / "monitor-selfsigned.key"
    h = _clean_host(host)
    names = ["localhost", h] if h not in ("0.0.0.0", "::", "") else ["localhost"]
    try:
        import ipaddress
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
        k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "laiath-harness-monitor")])
        sans = [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
        for n in names:
            try:
                sans.append(x509.IPAddress(ipaddress.ip_address(n)))
            except ValueError:
                sans.append(x509.DNSName(n))
        now = datetime.datetime.now(datetime.timezone.utc)
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
             .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
             .not_valid_after(now + datetime.timedelta(hours=24))
             .add_extension(x509.SubjectAlternativeName(sans), critical=False).sign(k, hashes.SHA256()))
        cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
        key_pem = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                  serialization.NoEncryption())
        with contextlib.suppress(OSError):
            key.unlink()
        fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # 0600 from creation, no world-readable window
        with os.fdopen(fd, "wb") as kf:
            kf.write(key_pem)
    except ImportError:
        san = ",".join(["IP:127.0.0.1"] + [("IP:" if re.fullmatch(r"[0-9.]+|[0-9a-fA-F:]+", n) else "DNS:") + n for n in names])
        r = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj",
                            "/CN=laiath-harness-monitor", "-addext", f"subjectAltName={san}",
                            "-keyout", str(key), "-out", str(cert)], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"could not generate a self-signed certificate (no cryptography module; openssl failed: {r.stderr.strip()[:200]})")
    with contextlib.suppress(OSError):
        os.chmod(key, 0o600)
    return str(cert), str(key)


def find_monitor():
    if not MONITOR.is_file():
        raise SystemExit(f"{MONITOR} not found")
    return MONITOR


def wait_bound_port(log, timeout=15.0, proc=None, offset=0):
    """Wait for the child server's `listening on <N>` log line after `offset` and return the bound port, or None."""
    end = time.time() + timeout
    pat = re.compile(r"(?:^|\n)listening on (\d+)\b")
    while True:
        try:
            with open(log, "rb") as fh:
                fh.seek(offset)
                text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            text = ""
        m = pat.search(text)
        if m:
            p = int(m.group(1))
            if p > 0:
                return p
        if proc is not None and proc.poll() is not None:
            return None
        if time.time() >= end:
            return None
        time.sleep(0.1)


_LEAF_NAMES_WARNED = False  # the missing-helper line prints once per process


def _leaf_names(pem_block):
    """Names a PEM certificate block carries: its DNS/IP SANs, else its subject CN. Read from the block itself
    (not ctx.get_ca_certs(), which lists only certs flagged CA), so a CA:FALSE leaf is covered."""
    global _LEAF_NAMES_WARNED
    decode = getattr(getattr(ssl, "_ssl", None), "_test_decode_cert", None)
    if decode is not None:
        import tempfile
        STATE_ROOT.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".pem", dir=str(STATE_ROOT))
        try:
            with os.fdopen(fd, "w", encoding="ascii") as fh:
                fh.write(pem_block + "\n")
            info = decode(tmp)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
        sans = [v for k, v in info.get("subjectAltName", ()) if k in ("DNS", "IP Address")]
        if sans:
            return sans
        return [v for rdn in info.get("subject", ()) for k, v in rdn if k == "commonName"]
    try:
        from cryptography import x509
        from cryptography.x509.oid import NameOID
    except ImportError:
        if not _LEAF_NAMES_WARNED:
            _LEAF_NAMES_WARNED = True
            print("launch: cannot read the TLS leaf names: ssl._ssl._test_decode_cert is missing on this interpreter "
                  "and the 'cryptography' package is not importable; probing with the URL host name", file=sys.stderr)
        return []
    cert = x509.load_pem_x509_certificate(pem_block.encode("ascii"))
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        san = None
    names = []
    if san is not None:
        for gn in san:
            if isinstance(gn, x509.DNSName):
                names.append(gn.value)
            elif isinstance(gn, x509.IPAddress):
                names.append(str(gn.value))
    if names:
        return names
    return [str(a.value) for a in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]


def _probe_https(url, cafile):
    """One readiness probe of an https URL: chain + hostname verified against `cafile` (the configured server cert,
    VERIFY_X509_PARTIAL_CHAIN so a self-signed leaf is a trust anchor), then the peer cert must equal that cert (pin).
    The cert may name only the public host, so the name checked is the cert's own SAN (the probe host when listed)."""
    u = urllib.parse.urlsplit(url)
    host, port = u.hostname, u.port or 443
    ctx = ssl.create_default_context(cafile=cafile)
    ctx.verify_flags |= getattr(ssl, "VERIFY_X509_PARTIAL_CHAIN", 0)
    pin = None
    name = host
    if cafile:
        pem = Path(cafile).read_text(encoding="ascii", errors="replace")
        m = re.search(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", pem, re.S)
        if not m:
            return False
        pin = ssl.PEM_cert_to_DER_cert(m.group(0))
        names = _leaf_names(m.group(0))
        if names and host not in names:
            name = names[0]
    with socket.create_connection((host, port), timeout=2) as raw:
        with ctx.wrap_socket(raw, server_hostname=name) as s:
            if pin is not None and s.getpeercert(binary_form=True) != pin:
                return False
            s.sendall(f"GET {u.path or '/'} HTTP/1.0\r\nHost: {u.netloc}\r\nConnection: close\r\n\r\n".encode("ascii"))
            status = s.recv(64).split(b" ", 2)
            return len(status) >= 2 and status[1].isdigit() and int(status[1]) < 400


def wait_ready(url, timeout=15.0, proc=None, cafile=None):
    end = time.time() + timeout
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            return False  # server exited (bind error, bad args): fail fast
        try:
            if url.startswith("https://"):
                if _probe_https(url, cafile):
                    return True
            else:
                urllib.request.urlopen(url, timeout=2).close()
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


# State lives under the checkout's `.laiath/tmp/` (rule: .claude/rules/environment-and-shell.md "Temp & scratch").
STATE_ROOT = REPO / ".laiath" / "tmp"


def registry_dir():
    return STATE_ROOT / "harness-monitor-sessions"


ACTIVE_TASK_AGE_S = 24 * 3600  # an in_progress task untouched for longer is not "active" for the binding rule
CHOICE_EXIT = 5


def active_task_roots(repo, now=None):
    """Roots of the active tasks of `repo`: in_progress `task.json` files updated within ACTIVE_TASK_AGE_S, plus the
    task of this session's pointer `.laiath/.sessions/<sid>.task`; a child collapses to its parent (epic parent + children = one root).
    Returns a sorted list of task dir names."""
    tdir = Path(repo) / ".laiath" / "tasks"
    now = time.time() if now is None else now
    meta = {}
    for f in tdir.glob("*/task.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict):
            meta[f.parent.name] = (d, f.stat().st_mtime)
    active = {n for n, (d, mt) in meta.items() if d.get("status") == "in_progress" and now - mt <= ACTIVE_TASK_AGE_S}
    sid = session_id()
    if sid:
        ptr = Path(repo) / ".laiath" / ".sessions" / (safe_sid(sid) + ".task")
        with contextlib.suppress(OSError):
            name = Path(ptr.read_text(encoding="utf-8").strip().replace("\\", "/")).name
            if name in meta:
                active.add(name)
    roots = set()
    for n in active:
        seen = set()
        while n not in seen and (meta.get(n, ({},))[0].get("parent") or "") in meta:
            seen.add(n)
            n = meta[n][0]["parent"]
        roots.add(n)
    return sorted(roots)


def session_id():
    """Session id of the calling Claude Code conversation (first non-empty of SESSION_ENV), else None."""
    for k in SESSION_ENV:
        v = os.environ.get(k, "").strip()
        if v:
            return v
    return None


def safe_sid(sid):
    """File-name form of a session id; same mapping as collect._safe_sid."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(sid))[:64]


def registry_path():
    sid = session_id()
    return registry_dir() / f"{safe_sid(sid) if sid else 'default'}.json"


@contextlib.contextmanager
def port_lock(timeout=LOCK_STALE_S + 5):
    """Serialise port pick + spawn across concurrent launches: an O_CREAT|O_EXCL lock file in the registry dir,
    taken over when older than LOCK_STALE_S, removed on exit."""
    d = registry_dir()
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "port.lock"
    end = time.time() + timeout
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE_S:
                    os.remove(lock)
                    continue
            except OSError:
                continue
            if time.time() >= end:
                raise SystemExit(f"could not take the launch lock {lock} within {timeout} s")
            time.sleep(0.1)
    try:
        yield
    finally:
        os.close(fd)
        try:
            os.remove(lock)
        except OSError:
            pass


def pid_running(pid):
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True)
        return any(len(row) > 1 and row[1] == str(pid) for row in csv.reader(r.stdout.splitlines()))
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def port_listeners(port):
    """Windows: pids listening on `port` (netstat; matched by the 0-port foreign address, locale-independent)."""
    r = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True)
    pids = set()
    for ln in r.stdout.splitlines():
        f = ln.split()
        if len(f) >= 5 and f[1].endswith(f":{port}") and f[2] in ("0.0.0.0:0", "[::]:0") and f[-1].isdigit():
            pids.add(int(f[-1]))
    return pids


def is_live(rec):
    """pid running AND its port bound; on Windows the pid must be the port's listener (pid-reuse guard). Windows lets a
    127.0.0.1 bind succeed beside a 0.0.0.0 listener, so there the netstat listener check is the bound check."""
    if not pid_running(rec["pid"]):
        return False
    if os.name == "nt":
        return rec["pid"] in port_listeners(rec["port"])
    return not port_free(rec["port"], _probe_host(rec.get("host", "127.0.0.1")))


def write_records(recs):
    p = registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    os.replace(tmp, p)  # atomic: a concurrent reader never sees a half-written file


def read_records():
    """Live records of this session; dead ones are dropped from the file."""
    p = registry_path()
    try:
        recs = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(recs, list):
        recs = []
    ok = [r for r in recs if isinstance(r, dict) and type(r.get("pid")) is int and type(r.get("port")) is int]
    live = [r for r in ok if is_live(r)]
    if len(live) != len(recs):
        write_records(live)
    return live


def kill_pid(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def stop_records(pid=None):
    """Stop live records of this session (all, or only `pid`); return the stopped ones."""
    recs = read_records()
    hit = [r for r in recs if pid is None or r["pid"] == pid]
    for r in hit:
        kill_pid(r["pid"])
    end = time.time() + 5  # let the ports go so a relaunch can reuse them
    while hit and time.time() < end and not all(port_free(r["port"], _probe_host(r.get("host", "127.0.0.1"))) for r in hit):
        time.sleep(0.2)
    if hit:
        write_records([r for r in recs if r not in hit])
    return hit


def do_stop(pid):
    if pid is not None and pid not in [r["pid"] for r in read_records()]:
        print(f"pid {pid} is not a monitor recorded for this session", file=sys.stderr)
        return 1
    hit = stop_records(pid)
    for r in hit:
        print(f"stopped monitor pid {r['pid']} port {r['port']}")
    if not hit:
        print("no monitor recorded for this session")
    return 0


def do_list():
    recs = read_records()
    for r in recs:
        print(f"pid {r['pid']} port {r['port']} url {r['url']} started {r['started']}")
    if not recs:
        print("no monitor recorded for this session")
    return 0


OPTIONS = """options:
  -r, --restart  stop this session's monitor(s) and start a new one
  -stop, --stop [PID]  stop them (or one pid)
  --list  show this session's monitors
  --keep-old  start another one next to the running one
  --host ADDR / --port N / --task DIR / --state-dir DIR / --open  apply to a new start (use with -r)"""


def spawn_monitor(mon, ns, host, tls, state, sid):
    """Start the monitor child under the port lock and confirm it bound the port picked for it; an auto-picked port
    whose bind failed is retried on the next port (MAX_TRIES). Returns (proc, port, log)."""
    start = DEFAULT_PORT
    for _ in range(MAX_TRIES):
        with port_lock():
            port = pick_port(ns.port, start=start, host=host)
            log = state / f"monitor-{port}.log"
            cmd = [sys.executable, str(mon), "--repo", str(ns.repo), "--host", host, "--port", str(port)]
            if sid:
                cmd += ["--session-id", sid]
            if tls:
                cmd += ["--tls-cert", str(ns.tls_cert), "--tls-key", str(ns.tls_key)]
            if ns.task:
                cmd += ["--task", str(ns.task)]
            if ns.state_dir:
                cmd += ["--state-dir", str(state)]
            if ns.open:
                cmd.append("--open")
            kw = {}
            if os.name == "nt":
                # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, not DETACHED_PROCESS: the monitor gets its own hidden console,
                # which its console children (machine-watch, git, python) inherit; a console-less monitor made each child
                # allocate a new console, which the default terminal opened as a window (or an 0x800700e8 error tab).
                kw["creationflags"] = 0x08000000 | 0x00000200
            else:
                kw["start_new_session"] = True
            log_offset = log.stat().st_size if log.exists() else 0
            with open(log, "ab") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL, **kw)
            if ns.no_wait:
                return proc, port, log
            bound = wait_bound_port(log, timeout=15.0, proc=proc, offset=log_offset)
        if bound is not None and (port == 0 or bound == port):
            return proc, bound, log
        alive = proc.poll() is None
        if alive:
            proc.terminate()
        elif proc.poll() == 2:  # the monitor refused to start (a usage or policy error), not a lost port race
            err = _last_error_line(log, log_offset)
            raise SystemExit(f"monitor exited with code 2: {err or 'no error line in the log'}; see {log}")
        if bound is None and alive:
            raise SystemExit(f"monitor did not report listening port within 15 s; see {log}")
        if ns.port is not None:
            err = _last_error_line(log, log_offset)
            raise SystemExit(f"monitor failed to bind port {port} (exit code {proc.poll()})" + (f": {err}" if err else "") + f"; see {log}")
        start = port + 1  # auto-picked port lost a race: try the next one
    raise SystemExit(f"no monitor port bound in {MAX_TRIES} tries from {DEFAULT_PORT}; pass --port")


def print_registry(rec):
    print(f"MONITOR_URL {rec['url']}")
    print(f"pid {rec['pid']}; log {rec.get('log')}; stop: "
          + (f"taskkill /PID {rec['pid']} /F" if os.name == "nt" else f"kill {rec['pid']}"))
    print(f"session registry: {registry_path()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int)
    ap.add_argument("--task")
    ap.add_argument("--state-dir")
    ap.add_argument("--tls-cert")
    ap.add_argument("--tls-key")
    ap.add_argument("--tls-self-signed", action="store_true",
                    help="non-loopback only: serve with a throwaway 24 h certificate; needs env LAIATH_MONITOR_LAN_APPROVED=<d-id>")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("-r", "--restart", action="store_true")
    ap.add_argument("-stop", "--stop", nargs="?", type=int, const=-1, metavar="PID")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--keep-old", action="store_true")
    ns = ap.parse_args(argv)
    if ns.stop is not None:
        return do_stop(None if ns.stop == -1 else ns.stop)
    if ns.list:
        return do_list()

    if bool(ns.tls_cert) != bool(ns.tls_key):
        ap.error("--tls-cert and --tls-key must be given together")
    host = _clean_host(ns.host)
    tls = bool(ns.tls_cert and ns.tls_key)
    if not tls and not _is_loopback(host):
        routes = ("allowed routes: (a) an SSH tunnel to the loopback monitor (ssh -L <port>:127.0.0.1:<port> <box>); "
                  "(b) --tls-cert and --tls-key with a certificate you supply; "
                  "(c) --tls-self-signed (a throwaway 24 h untrusted certificate; needs the user's approval, "
                  "env LAIATH_MONITOR_LAN_APPROVED=<d-id>). The monitor serves task state without a login.")
        if not ns.tls_self_signed:
            print(f"NONLOOPBACK-NEEDS-CONSENT host={host}\n{routes}", file=sys.stderr)
            return 6
        if not lan_approved(os.environ.get("LAIATH_MONITOR_LAN_APPROVED", "")):
            print(f"LAN-NEEDS-APPROVAL host={host}: no approved decision record named by LAIATH_MONITOR_LAN_APPROVED\n{routes}",
                  file=sys.stderr)
            return 6
        ns.tls_cert, ns.tls_key = make_self_signed(ns.repo, host)
        tls = True
        print(f"self-signed certificate {ns.tls_cert} (24 h, untrusted: clients must trust this file or accept a warning; never commit it)")
    mon = find_monitor()
    if not ns.restart and not ns.keep_old:
        live = read_records()
        if live:
            rec = live[-1]
            print_registry(rec)
            print("already running (reused)")
            rec_host = _clean_host(rec.get("host", "127.0.0.1"))
            if host != rec_host:
                print(f"hint: --host {ns.host} differs from the running monitor (host {rec_host}); it only applies with -r")
            if ns.port is not None and ns.port != rec["port"]:
                print(f"hint: --port {ns.port} differs from the running monitor (port {rec['port']}); it only applies with -r")
            if ns.task and ns.task != rec.get("task"):
                print(f"hint: --task {ns.task} differs from the running monitor's task; it only applies with -r")
            print(OPTIONS)
            return 0
    if not ns.task and os.environ.get("LAIATH_MONITOR_TASK_BIND") != "off":
        roots = active_task_roots(ns.repo)
        if len(roots) == 1:
            ns.task = f".laiath/tasks/{roots[0]}"
        elif len(roots) > 1:
            print("TASK-CHOICE: several unrelated active tasks; relaunch with --task <chosen>")
            for i, r in enumerate(roots, 1):
                print(f"{i}. .laiath/tasks/{r}")
            return CHOICE_EXIT
    if not ns.keep_old:
        for r in stop_records():
            print(f"stopped old monitor pid {r['pid']} port {r['port']}")
    state = Path(ns.state_dir) if ns.state_dir else STATE_ROOT
    state.mkdir(parents=True, exist_ok=True)
    sid = session_id()
    if not sid:
        print("warning: no session id in the environment (" + ", ".join(SESSION_ENV)
              + "); the monitor follows the newest transcript of the project", file=sys.stderr)
    proc, port, log = spawn_monitor(mon, ns, host, tls, state, sid)
    url = f"{'https' if tls else 'http'}://{_url_host(_probe_host(host))}:{port}/"
    if not ns.no_wait and not wait_ready(url, timeout=15.0, proc=proc, cafile=ns.tls_cert if tls else None):
        if proc.poll() is None:
            proc.terminate()
        raise SystemExit(f"monitor did not answer {url} within 15 s (exit code {proc.poll()}); see {log}")
    recs = read_records()
    recs.append({"pid": proc.pid, "port": port, "host": host, "url": url, "log": str(log),
                 "task": ns.task,
                 "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")})
    write_records(recs)
    print_registry(recs[-1])
    print(OPTIONS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
