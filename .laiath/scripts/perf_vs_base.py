# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Shared perf-vs-base runner (harness-owned), inlined into the at-base command by validation_status.py
# (plan.md D14), so the base tree needs no copy. Existing entry considered: a per-task perf driver.
# Rejected: the base tree would need that task file.
# Rules: tree root = cwd; stdlib + repo modules only; argv lists only; stops only its own server child.
# Role $LAIATH_VALIDATION_ROLE: `base` prints `PERF_BASE <metric>_<pt>=<v>` per metric; else `head`: reads
# $LAIATH_PERF_BASE (JSON {"<metric>_<pt>": [float, ...]}), prints `PERF_RATIO` per metric and
# `PERF_VS_BASE role=head ok=<bool>` (ok=false on a missing metric; with --judge-mtp-step also the judge gates).
# Exit: PERF_BASE_MISSING (2); PERF_METRIC_MISSING (1); `INFRA crate-fetch` / `PERF_TREE_MISSING` last line (1).
# No --ready-timeout: wait until ready or the server exits (exit 1). An expired explicit one runs a
# proc_snapshot hang capture, prints `PERF_SERVER_NOT_READY pt=<pt> timeout capture=<dir|none>`, exits 75.
# Test injection (argv prefix, JSON array or one word): LAIATH_PERF_CARGO, _SERVER_BIN, _PYTEST, _CAPTURE.
import argparse
import importlib
import json
import math
import os
import re
import shlex
import socket
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

_FETCH_RE = re.compile(
    r"error: failed to download|spurious network error|Could(?:n't| not) resolve host"
    r"|failed to get .* as a dependency|network failure seems to have happened"
    r"|no matching package named|attempting to make an HTTP request, but --offline was specified"
    r"|failed to query replaced source registry|Unable to update registry",
    re.I,
)
_REAL_RE = re.compile(r"^error\[E\d+\]|^error: could not compile", re.M)
_METRIC_RE = re.compile(r"^[A-Za-z_][\w.]*$")
# Not ratio-able: decode_bw_peak_gbps is constant; decode_tps_gain_pct is a signed delta (<= 0 on a tie).
_SKIP_METRICS = {"decode_bw_peak_gbps", "decode_tps_gain_pct"}
READY_TIMEOUT_EXIT = 75  # validation_status.py DRIVER_INCONCLUSIVE_EXIT
_CAPTURE_SCRIPT = "skills/debug/live_capture/proc_snapshot.py"


class _ReadyTimeout(Exception):
    pass


def _env_argv(name, default):
    v = os.environ.get(name, "")
    if not v.strip():
        return list(default)
    if v.lstrip().startswith("["):
        try:
            a = json.loads(v)
        except ValueError:
            a = None
        if not (isinstance(a, list) and a and all(isinstance(x, str) for x in a)):
            print(f"PERF_BAD_ENV {name}", flush=True)
            sys.exit(1)
        return a
    return [v]


def _declares_diagnostics(root):
    """True when the tree's laiath-api manifest declares a `diagnostics` feature (base commits predate it)."""
    try:
        text = (Path(root) / "laiath/crates/laiath-api/Cargo.toml").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    in_features = False
    for ln in text.splitlines():
        if ln.lstrip().startswith("["):
            in_features = ln.strip() == "[features]"
        elif in_features and ln.startswith("diagnostics"):
            return True
    return False


def cargo_argvs(root, diagnostics=False):
    cargo = _env_argv("LAIATH_PERF_CARGO", ["cargo"])
    base = cargo + ["build", "--release", "--offline", "--locked"]
    # The feature is requested only by callers that need the diagnostic observables (parity), and only when the
    # checked-out tree declares it: an undeclared feature makes cargo fail on a base commit.
    extra = ",diagnostics" if diagnostics and _declares_diagnostics(root) else ""
    return [
        (base + ["-p", "laiath-engine", "--features", "sycl" + extra], Path(root) / "laiath"),
        (base + ["-p", "laiath-api", "--features", "sycl,http" + extra], Path(root) / "laiath"),
    ]


def admin_args(bin_argv):
    """["--enable-admin"] when the server binary lists the flag in --help, else [].

    Admin routes are mounted only with the flag, but older binaries reject unknown flags, so the flag is probed.
    """
    try:
        p = subprocess.run(list(bin_argv) + ["--help"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    return ["--enable-admin"] if "--enable-admin" in (p.stdout or "") else []


def server_bin(root):
    name = "laiath-api.exe" if os.name == "nt" else "laiath-api"
    return _env_argv("LAIATH_PERF_SERVER_BIN",
                     [str(Path(root) / "laiath" / "target" / "release" / name)])


def pytest_argv(test, pt, base_url):
    prefix = _env_argv("LAIATH_PERF_PYTEST", [sys.executable, "-m", "pytest"])
    return prefix + ["-s", f"{test}[{pt}]", "--base-url", base_url]


def oneapi_setvars(os_name, which_icpx, environ, isfile):
    if os_name != "posix" or which_icpx:
        return None
    cands = []
    root = (environ.get("ONEAPI_ROOT") or "").rstrip("/")
    if root:
        cands.append(root + "/setvars.sh")
    cands.append("/opt/intel/oneapi/setvars.sh")
    for c in cands:
        if isfile(c):
            return c
    return None


def _import_oneapi_env():
    import shutil
    path = oneapi_setvars(os.name, shutil.which("icpx"), os.environ, os.path.isfile)
    if not path:
        return
    try:
        p = subprocess.run(["bash", "-c", f". {shlex.quote(path)} >/dev/null 2>&1; env -0"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           timeout=120)  # basis: setvars.sh takes seconds; 120 s stuck-shell backstop
    except (OSError, subprocess.SubprocessError):
        return
    if p.returncode != 0:
        return
    for item in p.stdout.split(b"\0"):
        k, sep, v = item.decode("utf-8", "replace").partition("=")
        if sep and k:
            os.environ[k] = v


def fetch_failure(output):
    if _REAL_RE.search(output):
        return None
    for ln in output.splitlines():
        if _FETCH_RE.search(ln):
            return ln.strip()[:200]
    return None


_LOCK_DRIFT = "needs to be updated but --locked was passed"


def _tail(text, n):
    return "\n".join(text.splitlines()[-n:])


def _build(root, diagnostics=False):
    for argv, cwd in cargo_argvs(root, diagnostics):
        print("PERF_BUILD " + shlex.join(argv), flush=True)
        try:
            p = subprocess.run(argv, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"PERF_BUILD_FAILED cannot run {argv[0]}: {e}", flush=True)
            return 1
        out = p.stdout or ""
        if p.returncode != 0 and "--locked" in argv and _LOCK_DRIFT in out:
            # A base commit can carry a Cargo.lock that lags its manifests; the baseline must still build the
            # unchanged base code, so retry once offline without --locked (cargo only fixes the lock file).
            argv = [a for a in argv if a != "--locked"]
            print("PERF_BUILD_LOCK_DRIFT retry " + shlex.join(argv), flush=True)
            try:
                p = subprocess.run(argv, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   encoding="utf-8", errors="replace")
            except OSError as e:
                print(f"PERF_BUILD_FAILED cannot run {argv[0]}: {e}", flush=True)
                return 1
            out = p.stdout or ""
        if p.returncode != 0:
            print(_tail(out, 80), flush=True)
            why = fetch_failure(out)
            if why:
                print(f"INFRA crate-fetch {why}", flush=True)
                return 1
            print(f"PERF_BUILD_FAILED rc={p.returncode}", flush=True)
            return 1
        print(_tail(out, 5), flush=True)
    return 0


def _load_tree(root, profile, model_dir):
    for sub in ("workloads/ci-profiles", "workloads/tests_e2e"):
        sys.path.insert(0, str(Path(root) / sub))
    mods = {}
    for mod, names in (("server_echo", ("server_env", "wait_ready", "echo_server_argv")),
                       ("resolve_ci_profile", ("resolve_profile",))):
        try:
            m = importlib.import_module(mod)
        except ImportError:
            print(f"PERF_TREE_MISSING {mod}", flush=True)
            return None
        for n in names:
            if not hasattr(m, n):
                print(f"PERF_TREE_MISSING {mod}.{n}", flush=True)
                return None
        mods[mod] = m
    try:
        res = mods["resolve_ci_profile"].resolve_profile(profile, model_dir)
    except SystemExit:
        print(f"PERF_TREE_MISSING profile:{profile}", flush=True)
        return None
    return mods["server_echo"], res


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stop(proc):
    # basis: 30 s lets the server unload after terminate(); 30 s reaps after kill(); never judges a hang.
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)


def _capture_hang(root, proc):
    """Hang capture dir (kept outside the run's temp dir, never removed), or "none"."""
    argv = _env_argv("LAIATH_PERF_CAPTURE", [sys.executable, _CAPTURE_SCRIPT])
    if not os.environ.get("LAIATH_PERF_CAPTURE", "").strip() and not (Path(root) / _CAPTURE_SCRIPT).is_file():
        return "none"
    out = Path(tempfile.mkdtemp(prefix="laiath-perf-ready-")) / "ready-capture"
    try:
        # basis: proc_snapshot --budget is 90 s; +10 s as validation_status.py
        r = subprocess.run(argv + ["hang", "--tree", str(proc.pid), "--out", str(out)], cwd=str(root),
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           encoding="utf-8", errors="replace", timeout=100)
    except (OSError, subprocess.SubprocessError):
        return "none"
    print(_tail(r.stdout or "", 5), flush=True)
    return str(out) if r.returncode in (0, 3) and Path(out).is_dir() else "none"


def _pos_num(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) and v > 0)


def report_metrics(report, pt):
    suffix = _suffix(pt)
    out = {}
    comp = report.get("comparison") if isinstance(report, dict) else None
    if isinstance(comp, dict):
        for k, v in comp.items():
            if k in _SKIP_METRICS or not _METRIC_RE.match(k) or not _pos_num(v):
                continue
            out[f"{k}_{suffix}"] = float(v)
    return out


def _run_point(root, pt, args, res, helpers, tmp):
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    argv = (server_bin(root)
            + (["--gguf", res["GGUF_FILE"]] if res.get("GGUF_FILE") else [])
            + ["--host", "127.0.0.1", "--port", str(port)] + shlex.split(res["SERVER_ARGS"]))
    ptn = _suffix(pt)
    log_path = tmp / f"server-{ptn}.log"
    rdir = tmp / f"report-{ptn}"
    rdir.mkdir()
    fail = None
    timed_out = False
    with open(log_path, "wb") as lf:
        helpers.echo_server_argv(argv)
        try:
            proc = subprocess.Popen(argv, cwd=str(root), env=helpers.server_env(argv[0]),
                                    stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
        except OSError as e:
            print(f"PERF_SERVER_FAILED pt={pt} cannot start {argv[0]}: {e}", flush=True)
            return None
        try:
            wait = math.inf if args.ready_timeout is None else args.ready_timeout
            if not helpers.wait_ready(base_url, proc, timeout=wait, interval=0.5):
                rc = proc.poll()
                if rc is None:
                    timed_out = True
                    cap = _capture_hang(root, proc)
                fail = (f"PERF_SERVER_NOT_READY pt={pt} "
                        + (f"exited rc={rc}" if rc is not None else f"timeout capture={cap}"))
            else:
                env = dict(os.environ)
                env["LAIATH_WL_REPORT_DIR"] = str(rdir)
                sys.stdout.flush()
                try:
                    r = subprocess.run(pytest_argv(args.test, pt, base_url + "/v1"),
                                       cwd=str(root), env=env)
                    if r.returncode != 0:
                        fail = f"PERF_PYTEST_FAILED pt={pt} rc={r.returncode}"
                except OSError as e:
                    fail = f"PERF_PYTEST_FAILED pt={pt} cannot run pytest: {e}"
        finally:
            _stop(proc)
    if fail:
        try:
            print(_tail(log_path.read_text(encoding="utf-8", errors="replace"), 40), flush=True)
        except OSError:
            pass
        print(fail, flush=True)
        if timed_out:
            raise _ReadyTimeout()
        return None
    files = sorted(rdir.glob("perf-sweep-*.json"))
    if not files:
        print(f"PERF_REPORT_MISSING pt={pt}", flush=True)
        return None
    try:
        report = json.loads(files[0].read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"PERF_REPORT_MISSING pt={pt} unreadable {files[0].name}: {e}", flush=True)
        return None
    return report_metrics(report, pt)


def _load_base():
    raw = os.environ.get("LAIATH_PERF_BASE", "")
    try:
        data = json.loads(raw) if raw.strip() else {}
    except ValueError:
        data = {}
    out = {}
    if isinstance(data, dict):
        for m, vals in data.items():
            if isinstance(vals, list):
                good = [float(x) for x in vals if _pos_num(x)]
                if good:
                    out[str(m)] = good
    return out


def head_lines(head, base):
    lines, missing = [], []
    for m in sorted(base):
        if any(m.startswith(s + "_") for s in _SKIP_METRICS):
            continue  # a base recorded before the metric was skipped
        if m not in head:
            missing.append(m)
            continue
        b = statistics.median(base[m])
        h = head[m]
        r = h / b
        lines.append(f"PERF_RATIO {m}={h!r} base={b!r} ratio={r:.4f}")
    return lines, missing, not missing


_suffix = lambda pt: re.sub(r"[^\w.]", "_", pt)  # noqa: E731


def _fmt(v, spec=".4f"):
    return "nan" if v is None else format(v, spec)


# Existing entry considered: a task-local wrapper reading the PERF_RATIO lines. Rejected: the at-base
# command inlines only this script (plan.md section 26 B), so the judge lives here, opt-in.
def judge_lines(head, base, points, ks, drops, hit_points, policy):
    """Pure V23 judge: (lines, ok): accept-corrected decode step ratio, accept-drop guard, TTFT/hit ceilings."""
    miss = [k for k in ("decode_min", "ttft_max") if not _pos_num((policy or {}).get(k))]
    if miss:
        return [f"PERF_JUDGE policy-missing {k}" for k in miss], False
    floor, ceil = policy["decode_min"], policy["ttft_max"]

    def pair(key):
        if key in head and key in base and base[key]:
            return head[key], statistics.median(base[key])
        return None

    lines, ok_bound = [], True
    steps, drops_seen, raws, margins = [], [], [], []
    for pt in points:
        sx = _suffix(pt)
        bound = drops.get(pt)
        for mode in ("throttled", "unthrottled"):
            t = pair(f"decode_tps_{mode}_{sx}")
            a = pair(f"accept_{mode}_{sx}")
            if t is None or a is None:
                continue
            (tps_h, tps_b), (acc_h, acc_b) = t, a
            r = tps_h / tps_b
            sk = [r * (1 + k * acc_b) / (1 + k * acc_h) for k in ks]
            d = acc_b - acc_h
            raws.append(r)
            steps.extend(sk)
            drops_seen.append(d)
            if bound is not None:
                margins.append((bound - d, f"{mode}_{sx}"))
            lines.append(f"PERF_STEP {mode}_{sx} tps_ratio={r:.4f} acc_head={acc_h:.4f} acc_base={acc_b:.4f} "
                         + " ".join(f"step_k{k}={v:.4f}" for k, v in zip(ks, sk))
                         + f" drop={d:.4f} bound={'none' if bound is None else format(bound, 'g')}")
    for pt in points:
        if pt not in drops:
            ok_bound = False
            lines.append(f"PERF_JUDGE bound-missing pt={pt}")
    n, want = len(drops_seen), 2 * len(points)
    mn = min(steps) if steps else None
    ok_step = n == want and mn is not None and mn >= floor
    lines.append(f"PERF_JUDGE gate=decode_step n={n} k={','.join(str(k) for k in ks)} min_step_ratio={_fmt(mn)} "
                 f"floor={floor:g} ok={int(ok_step)}")
    wm = min(margins) if margins else None
    ok_acc = ok_bound and n == want and len(margins) == n and wm is not None and wm[0] >= 0
    lines.append(f"PERF_JUDGE gate=accept_drop n={n} max_drop={_fmt(max(drops_seen) if drops_seen else None)} "
                 f"min_margin={_fmt(wm[0] if wm else None)} worst={wm[1] if wm else 'none'} ok={int(ok_acc)}")
    ok_all = ok_step and ok_acc
    for gate, pts in (("ttft_warm", [(p, f"ttft_warm_ms_{_suffix(p)}") for p in points]),
                      ("hit_prefill", [(p, f"hit_prefill_ms_{_suffix(p)}") for p in hit_points])):
        if gate == "hit_prefill" and not hit_points:
            continue
        rs = []
        for _, key in pts:
            pr = pair(key)
            if pr is not None:
                rs.append(pr[0] / pr[1])
        g_ok = len(rs) == len(pts) and max(rs) <= ceil
        ok_all = ok_all and g_ok
        lines.append(f"PERF_JUDGE gate={gate} n={len(rs)} max_ratio={_fmt(max(rs) if rs else None)} "
                     f"ceil={ceil:g} ok={int(g_ok)}")
    lines.append(f"PERF_JUDGE gate=decode_raw n={n} min_ratio={_fmt(min(raws) if raws else None)} diagnostic=1")
    return lines, ok_all


def _load_policy(root):
    try:
        data = json.loads((root / ".laiath" / "pr-review-policy.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    perf = data.get("perf") if isinstance(data, dict) else None
    return perf if isinstance(perf, dict) else {}


def _int_list(s):
    try:
        v = [int(x) for x in s.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma separated int list: {s!r}")
    if not v or any(k < 1 for k in v):
        raise argparse.ArgumentTypeError(f"every K must be >= 1: {s!r}")
    return v


def _drop_map(s):
    out = {}
    for pair in s.split(","):
        pt, sep, val = pair.partition("=")
        try:
            f = float(val)
        except ValueError:
            f = None
        if not sep or not pt.strip() or f is None or not math.isfinite(f) or f < 0:
            raise argparse.ArgumentTypeError(f"expected <pt>=<float>[,<pt>=<float>...], got {s!r}")
        out[pt.strip()] = f
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="shared perf-vs-base runner")
    ap.add_argument("--profile", required=True, help="ci profile name")
    ap.add_argument("--test", required=True, help="pytest node id without the param")
    ap.add_argument("--points", required=True, help="comma separated param ids")
    ap.add_argument("--key", required=True, help="case id (reported in PERF_BASE_MISSING)")
    ap.add_argument("--model-dir", default=os.environ.get("LAIATH_MODEL_DIR", ""))
    ap.add_argument("--ready-timeout", type=float, default=None,
                    help="seconds to wait for server readiness; unset waits until ready or the server exits")
    ap.add_argument("--judge-mtp-step", type=_int_list, default=None,
                    help="K list (e.g. 2,3): judge the accept-corrected decode step ratio (head role only)")
    ap.add_argument("--judge-accept-drop", type=_drop_map, default=None,
                    help="per-point accept-drop bound map, e.g. 1k=0.085,2k=0.03 (required with the judge)")
    ap.add_argument("--judge-hit-points", default="", help="points whose hit_prefill_ms is gated")
    args = ap.parse_args(argv)
    points = [p.strip() for p in args.points.split(",") if p.strip()]
    if not points:
        ap.error("--points is empty")
    hit_points = [p.strip() for p in args.judge_hit_points.split(",") if p.strip()]
    if any(p not in points for p in hit_points):
        ap.error("--judge-hit-points must each be in --points")
    if args.judge_mtp_step and not args.judge_accept_drop:
        ap.error("--judge-accept-drop is required with --judge-mtp-step")

    root = Path(os.getcwd())
    role = "base" if os.environ.get("LAIATH_VALIDATION_ROLE") == "base" else "head"
    base = {}
    if role == "head":
        base = _load_base()
        if not base:
            print(f"PERF_BASE_MISSING key={args.key}", flush=True)
            return 2

    if not args.model_dir:
        print("PERF_TREE_MISSING model-dir", flush=True)
        return 1
    loaded = _load_tree(root, args.profile, args.model_dir)
    if loaded is None:
        return 1
    helpers, res = loaded
    _import_oneapi_env()
    if _build(root) != 0:
        return 1

    metrics = {}
    with tempfile.TemporaryDirectory(prefix="perf_vs_base_") as td:
        for pt in points:
            try:
                got = _run_point(root, pt, args, res, helpers, Path(td))
            except _ReadyTimeout:
                return READY_TIMEOUT_EXIT
            if got is None:
                return 1
            metrics.update(got)

    if role == "base":
        for m in sorted(metrics):
            print(f"PERF_BASE {m}={metrics[m]!r}", flush=True)
        return 0
    lines, missing, ok = head_lines(metrics, base)
    for ln in lines:
        print(ln, flush=True)
    for m in missing:
        print(f"PERF_METRIC_MISSING {m}", flush=True)
    if args.judge_mtp_step:
        jl, jok = judge_lines(metrics, base, points, args.judge_mtp_step, args.judge_accept_drop,
                              hit_points, _load_policy(root))
        for ln in jl:
            print(ln, flush=True)
        ok = ok and jok
    print(f"PERF_VS_BASE role=head ok={'true' if ok else 'false'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
