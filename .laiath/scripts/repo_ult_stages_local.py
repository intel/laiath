# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""In-repo repo-wide ULT stages (T1 cargo unit tests, Kernel ULT). Stdlib only; no side effect on import.

Same call surface repo_ult.py uses: run_stages, partial_cmds, CHILD_NOTE, child_note.
"""
import csv
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

IMPL = "in-repo/1"
CHILD_NOTE = None
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import remote_guard  # noqa: E402
import remote_job  # noqa: E402
import remote_sync  # noqa: E402
import remote_test  # noqa: E402
_SUMMARY = re.compile(r"PER-TEST-SUMMARY\s+(.*)$")


def child_note(pid, phase):
    if CHILD_NOTE is not None:
        CHILD_NOTE(pid, phase)


def t1_crates(ws: Path) -> list:
    """Crates of the `rust/*` unit rows of workloads/tests_catalog.csv, in file order."""
    p = Path(ws) / "workloads" / "tests_catalog.csv"
    if not p.is_file():
        return []
    out = []
    with open(p, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = (row.get("id") or "").strip()
            if rid.startswith("rust/") and (row.get("tier") or "").strip() == "unit":
                out.append(rid[len("rust/"):])
    return out


def kult_targets(ws: Path) -> list:
    d = Path(ws) / "laiath" / "crates" / "laiath-kernels" / "tests"
    if not d.is_dir():
        return []
    stems = {f.stem for pat in ("*_ult.rs", "*_test.rs") for f in d.glob(pat)}
    return sorted(stems)


def _result(result, reason="", exit_=None, wall_s=0, counts=None, failed=None, log=""):
    return {"result": result, "exit": exit_, "reason": reason, "wall_s": wall_s, "counts": counts or {},
            "failed_tests": failed or [], "quarantined_tests": [], "log": log}


def parse_summary(text: str):
    """(counts, verdict, failing) from the last PER-TEST-SUMMARY line, or (None, None, [])."""
    last = None
    for line in text.splitlines():
        m = _SUMMARY.search(line)
        if m:
            last = m.group(1)
    if last is None:
        return None, None, []
    kv = dict(tok.split("=", 1) for tok in last.split() if "=" in tok)
    counts = {k: int(kv[k]) for k in ("total", "pass", "fail", "skip", "self_skip") if kv.get(k, "").isdigit()}
    failing = [] if kv.get("failing", "-") == "-" else kv["failing"].split(",")
    return counts, kv.get("verdict"), failing


def _child(argv, cwd, env, log_path: Path, log_cb) -> int:
    """One per_test_run child; output teed to log_path and log_cb. Bounded: one process, one read loop."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as fh:
        try:
            proc = subprocess.Popen([str(a) for a in argv], cwd=str(cwd), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError as e:
            fh.write(f"spawn-error: {e}\n".encode())
            return 127
        child_note(proc.pid, "stage")
        try:
            for raw in proc.stdout:
                fh.write(raw)
                fh.flush()
                try:
                    log_cb(raw.decode("utf-8", "replace").rstrip("\n"))
                except Exception:
                    pass
            return proc.wait()
        finally:
            child_note(0, "")


def _run_cargo_stage(label, cargo_args, ws, logs_dir, log_cb, env) -> dict:
    log_path = Path(logs_dir) / f"{label}.log"
    argv = [sys.executable, str(SCRIPTS / "per_test_run.py"), "run", "--kind", "cargo", "--",
            "cargo", "test", "--no-fail-fast"] + cargo_args
    t0 = time.time()
    rc = _child(argv, Path(ws) / "laiath", env, log_path, log_cb)
    wall = int(time.time() - t0)
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    counts, verdict, failing = parse_summary(text)
    if counts is None:
        return _result("fail", f"no-summary:child-exit:{rc}", rc, wall, {}, [], str(log_path))
    ok = verdict == "PASS" and rc == 0
    return _result("pass" if ok else "fail", "" if ok else f"verdict={verdict}", rc, wall, counts,
                   [] if ok else failing, str(log_path))


def _gpu_present(gpu_probe, env) -> bool:
    try:
        p = subprocess.run([sys.executable, str(gpu_probe)], capture_output=True, text=True, env=env, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0 and any(ln.startswith("MEM ") for ln in p.stdout.splitlines())


def _remote_exec(env) -> str:
    v = (env.get("LAIATH_GPU_EXEC") or "").strip()
    return "" if v in ("", "local") else v


def _git_out(ws, *args) -> str:
    try:
        p = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    return p.stdout.strip() if p.returncode == 0 else ""


_SETVARS_SRC = f"[ -f {remote_test.SETVARS} ] && . {remote_test.SETVARS} >/dev/null 2>&1; "
_KT = "laiath/crates/laiath-kernels/tests"


def _setvars_src(env) -> str:
    """oneAPI setup sourced on the box before the kult probe and job: `LAIATH_KULT_SETVARS` (a script path on the
    box, e.g. a box env.sh when oneAPI is not at the standard place), else the standard setvars.sh. On a Windows
    host MSYS bash rewrites an exported `/mnt/...` value into `<git root>/mnt/...` before python.exe reads it;
    `remote_sync._box_dest` undoes that rewrite so the box gets its own path."""
    v = ((env or {}).get("LAIATH_KULT_SETVARS") or "").strip()
    if not v:
        return _SETVARS_SRC
    q = shlex.quote(remote_sync._box_dest(v))
    return f"[ -f {q} ] && . {q} >/dev/null 2>&1; "


def _container_wrapper(line) -> bool:
    try:
        toks = shlex.split(line or "")
    except ValueError:
        toks = (line or "").split()
    return any(Path(t).name == "remote_test.py" for t in toks) and "--container" in toks


def _container_target(line, sync: bool):
    """(box, container) of a `remote_test.py --box B --container C` line: the exec shape (trailing `--`, no `--sync`)
    or, with sync=True, the `--sync` shape; None for any other line."""
    try:
        toks = shlex.split(line or "")
    except ValueError:
        return None
    if not any(Path(t).name == "remote_test.py" for t in toks):
        return None
    if sync != ("--sync" in toks) or (not sync and (not toks or toks[-1] != "--")):
        return None
    vals = []
    for flag in ("--box", "--container"):
        if flag not in toks:
            return None
        i = toks.index(flag)
        if i + 1 >= len(toks) or toks[i + 1].startswith("-"):
            return None
        vals.append(toks[i + 1])
    return vals[0], vals[1]


def _container_exec_target(line):
    return _container_target(line, False)


def _container_sync_target(line):
    return _container_target(line, True)


def _workdir_sync_cmd(line) -> str:
    """The sync command a `remote_test.py ... --workdir <d> --` LAIATH_GPU_EXEC implies (the same line with `--sync`
    for its trailing `--`), used when LAIATH_GPU_SYNC is unset; '' for any other wrapper."""
    try:
        toks = shlex.split(line or "")
    except ValueError:
        return ""
    if toks and toks[-1] == "--":
        toks = toks[:-1]
    if not any(Path(x).name == "remote_test.py" for x in toks) or "--workdir" not in toks or "--container" in toks:
        return ""
    return shlex.join(toks + ["--sync"])


def _derived_sync(exec_line) -> str:
    """The `--sync` line of a bare-box `remote_test.py ... --workdir <d> --` EXEC line, else ""."""
    try:
        toks = shlex.split(exec_line or "")
    except ValueError:
        return ""
    if not any(Path(t).name == "remote_test.py" for t in toks):
        return ""
    if "--workdir" not in toks or "--container" in toks or "--sync" in toks:
        return ""
    if not toks or toks[-1] != "--":
        return ""
    return shlex.join(toks[:-1] + ["--sync"])


def _device_selector(env) -> str:
    """`export ONEAPI_DEVICE_SELECTOR=<v>; ` for a non-blank LAIATH_KULT_DEVICE_SELECTOR, else ''."""
    v = ((env or {}).get("LAIATH_KULT_DEVICE_SELECTOR") or "").strip()
    return "export ONEAPI_DEVICE_SELECTOR=" + shlex.quote(v) + "; " if v else ""


def _probe_cmd(tree: str, env=None) -> str:
    env = env or {}
    sel = _device_selector(env)
    gpu_probe = env.get("LAIATH_GPU_PROBE") or "sycl-ls"
    gpu_expect = shlex.quote(env.get("LAIATH_GPU_EXPECT") or "level_zero:gpu")
    script = (
        _setvars_src(env) + "\n"
        + (sel.rstrip("; ") + "\n" if sel else "") +
        f"cd {shlex.quote(tree)} || {{ echo 'KULT-STAMP STAMP-MISSING'; exit 0; }}\n"
        'echo "KULT-STAMP $(cat .synced_commit 2>/dev/null || echo STAMP-MISSING)"\n'
        'echo "KULT-SHIP $(cat .synced_ship 2>/dev/null)"\n'
        f'echo "KULT-GPU $({gpu_probe} 2>/dev/null | grep -c -E {gpu_expect})"\n'
        'for t in icpx cargo; do if command -v "$t" >/dev/null 2>&1; then echo "KULT-TOOL $t ok"; '
        'else echo "KULT-TOOL $t absent"; fi; done\n'
        f'for f in {_KT}/*_ult.rs {_KT}/*_test.rs; do [ -f "$f" ] && basename "$f" .rs; done '
        "| sort -u | sed 's/^/KULT-TARGET /'\n"
    )
    return "bash -lc " + shlex.quote(script)


def _kult_cargo_args(stems):
    args = ["-p", "laiath-kernels", "--features", "sycl"]
    for t in stems:
        args += ["--test", t]
    return args + ["--", "--test-threads=1"]


def _kult_prepare(ws, env, commit, emit, out, sync_lock=None):
    """Container check, sync, probe, KULT-* parse, stamp/gpu/tool checks. -> ((stage, gpu), None) on a stop, or (None, ctx)."""
    ex, sy_line = env.get("LAIATH_GPU_EXEC"), env.get("LAIATH_GPU_SYNC")
    tgt = _container_exec_target(ex)
    if (_container_wrapper(ex) and tgt is None) or (
            _container_wrapper(sy_line) and (tgt is None or _container_sync_target(sy_line) != tgt)):
        return out("not-run", "remote-container-exec"), None
    if not commit:
        return out("not-run", "remote-sync-failed"), None
    sync_cmd = env.get("LAIATH_GPU_SYNC") or ""
    exec_line = env["LAIATH_GPU_EXEC"]
    if not sync_cmd:
        sync_cmd = _workdir_sync_cmd(exec_line)
        if sync_cmd:
            emit("KULT-SYNC derived " + sync_cmd + "\n")
    if not sync_cmd:
        return out("not-run", "remote-no-sync"), None
    # The sync below ships `commit`: the probe, poll and stamp calls must not re-ship (a remote_test.py --workdir
    # wrapper would ship the dirty working tree, remove .synced_commit/.synced_ship and read `stamp-changed`),
    # whether the sync was derived or set in LAIATH_GPU_SYNC (s2q repo-ult 2026-12-13, kult stamp-changed).
    exec_line = "LAIATH_GPU_NO_SHIP=1 " + exec_line
    senv = {k: v for k, v in env.items() if k not in ("LAIATH_SYNC_TREE", "LAIATH_TASK_DIR")}
    if sync_lock is not None:
        with sync_lock:
            sy = remote_guard.run_sync(sync_cmd, commit, "true", ws, senv)
    else:
        sy = remote_guard.run_sync(sync_cmd, commit, "true", ws, senv)
    emit((sy.get("out") or "").rstrip("\n") + "\n")
    if sy.get("rc") == 255:
        return out("infra-interrupted", "sync-255"), None
    tree = remote_guard.exec_tree(sy.get("exec"))
    if sy.get("rc") != 0 or sy.get("synced") != commit or not tree:
        return out("not-run", "remote-sync-failed"), None
    run = remote_job.run_from_wrapper(exec_line)
    try:
        probe_s = float(env.get("LAIATH_KULT_PROBE_TIMEOUT_S") or 180)
    except ValueError:
        probe_s = 180.0
    if not (0 < probe_s < float("inf")):
        probe_s = 180.0
    rc, pout = remote_job.run_from_wrapper(exec_line, timeout_s=probe_s)(_probe_cmd(tree, env))
    if rc == 255:
        return out("infra-interrupted", "probe-255"), None
    kv = {"STAMP": "", "SHIP": "", "GPU": "0", "tools": {}, "targets": []}
    for raw in (pout or "").splitlines():
        line = raw.strip()
        if not line.startswith("KULT-"):
            continue
        emit(line + "\n")
        parts = line.split()
        if parts[0] == "KULT-STAMP" and len(parts) > 1:
            kv["STAMP"] = parts[1]
        elif parts[0] == "KULT-SHIP":
            kv["SHIP"] = parts[1] if len(parts) > 1 else ""
        elif parts[0] == "KULT-GPU" and len(parts) > 1:
            kv["GPU"] = parts[1]
        elif parts[0] == "KULT-TOOL" and len(parts) > 2:
            kv["tools"][parts[1]] = parts[2]
        elif parts[0] == "KULT-TARGET" and len(parts) > 1:
            kv["targets"].append(parts[1])
    if kv["STAMP"] in ("", "STAMP-MISSING"):
        return out("not-run", "remote-no-stamp"), None
    if kv["STAMP"] != commit:
        return out("not-run", "remote-stale"), None
    if not kv["GPU"].isdigit() or int(kv["GPU"]) < 1:
        return out("not-run", "no-gpu"), None
    for tool in ("icpx", "cargo"):
        if kv["tools"].get(tool) != "ok":
            return out("not-run", f"toolchain-absent:{tool}", "yes"), None
    return None, {"run": run, "tree": tree, "kv": kv, "env": env}


def _kult_execute(ctx, commit, job_id, cargo_args, emit, out, log_path):
    """Job on the synced box: start, poll, stamp check, summary parse. -> (stage, gpu)."""
    run, tree, kv, env = ctx["run"], ctx["tree"], ctx["kv"], ctx["env"]
    if cargo_args is None:
        if not kv["targets"]:
            return out("not-run", "catalog-empty", "yes")
        cargo_args = _kult_cargo_args(kv["targets"])
    cmd = (_setvars_src(env) + _device_selector(env) + "python3 ../.laiath/scripts/per_test_run.py run --kind cargo -- "
           "cargo test --no-fail-fast " + shlex.join(cargo_args))
    try:
        st = remote_job.start(run, job_id, cmd, tree + "/laiath", login=True)
    except RuntimeError as e:
        emit(f"REMOTE-JOB start-failed: {e}\n")
        return out("infra-interrupted", "start-failed", "yes")
    if st["state"] == "infra-interrupted":
        return out("infra-interrupted", "ssh-255", "yes")
    r = remote_job.poll(run, job_id, emit)
    if r["state"] == "infra-interrupted":
        return out("infra-interrupted", r.get("reason") or "job-lost", "yes")
    verdict, _got, _ship = remote_guard.check_stamp_ship(
        run, tree + "/" + remote_guard.STAMP_FILE, commit, want_ship=kv["SHIP"] or None, compare_ship=True)
    if verdict != "ok":
        return out("infra-interrupted", "stamp-changed", "yes")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    counts, pv, failing = parse_summary(text)
    jrc = r["rc"]
    if counts is None:
        return out("fail", f"no-summary:job-exit:{jrc}", "yes", exit_=jrc)
    ok = pv == "PASS" and jrc == 0
    return out("pass" if ok else "fail", "" if ok else f"verdict={pv}", "yes", exit_=jrc, counts=counts,
               failed=[] if ok else failing)


def _kult_remote(ws, logs_dir, log_cb, env, commit, job_id, cargo_args=None, log_name="kult.log"):
    """The one remote kult route: sync `commit`, probe, detached job, stamp checks. -> (stage dict, gpu).

    cargo_args None = every probed kult target (full stage); else exactly those args (kult-remote CLI)."""
    ws = Path(ws)
    log_path = Path(logs_dir) / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def out(result, reason, gpu="no", **kw):
        return _result(result, reason, wall_s=int(time.time() - t0), log=str(log_path), **kw), gpu

    with open(log_path, "w", encoding="utf-8") as fh:
        def emit(text):
            fh.write(text)
            fh.flush()
            for line in text.splitlines():
                try:
                    log_cb(line)
                except Exception:
                    pass

        stop, ctx = _kult_prepare(ws, env, commit, emit, out)
        if stop is not None:
            return stop
        return _kult_execute(ctx, commit, job_id, cargo_args, emit, out, log_path)


def _run_kult_remote(ws, logs_dir, log_cb, env):
    head = _git_out(ws, "rev-parse", "HEAD")
    return _kult_remote(ws, logs_dir, log_cb, env, head, f"kult-{head[:12]}")


def _run_kult_multi(ws, logs_dir, log_cb, env, spec):
    """Kult stage split by --test stem over several boxes in parallel; one merged record. -> (stage dict, gpu).

    spec = {"boxes": [{"name", "env"}...], "costs": {stem: seconds}} (design 2.2, 2.4, 2.5)."""
    import contextlib
    import threading
    import traceback
    import gpu_target
    import kult_shards
    import sweep_state
    ws = Path(ws)
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    commit = _git_out(ws, "rev-parse", "HEAD")
    log_path = logs_dir / "kult.log"
    boxes = spec["boxes"]
    names = [b["name"] for b in boxes]
    t0 = time.time()
    log_path.write_text("KULT-MULTI boxes=%s commit=%s\n" % (",".join(names), commit[:12]), encoding="utf-8")
    cb_lock, sync_lock = threading.Lock(), threading.Lock()

    def cb(line):
        with cb_lock:
            try:
                log_cb(line)
            except Exception:
                pass

    seats = []
    for b in boxes:
        benv = {k: v for k, v in env.items() if k not in gpu_target.KEYS}
        benv.update(b["env"])
        slug = sweep_state.box_slug(b["name"])
        seats.append({"name": b["name"], "slug": slug, "env": benv, "log": logs_dir / f"kult.{slug}.log",
                      "stop": None, "ctx": None, "stage": None, "gpu": "no", "stems": [], "est_s": 0})

    def shard_run(seat, fn):
        try:
            fn(seat)
        except Exception as e:
            seat["stage"], seat["gpu"] = _result("not-run", f"shard-harness-error:{type(e).__name__}", log=str(seat["log"])), "no"
            seat["ctx"] = None
            if seat.get("fh"):
                seat["fh"].write(traceback.format_exc())
                seat["fh"].flush()
            else:
                with open(seat["log"], "a", encoding="utf-8") as lf:
                    lf.write(traceback.format_exc())

    def run_threads(group, fn):
        ths = [threading.Thread(target=shard_run, args=(s, fn)) for s in group]
        for th in ths:
            th.start()
        for th in ths:
            th.join()

    with contextlib.ExitStack() as stack:
        for s in seats:
            s["fh"] = stack.enter_context(open(s["log"], "w", encoding="utf-8"))

            def emit(text, s=s):
                s["fh"].write(text)
                s["fh"].flush()
                for line in text.splitlines():
                    cb(f"[{s['slug']}] {line}")

            def out(result, reason, gpu="no", s=s, **kw):
                return _result(result, reason, wall_s=int(time.time() - t0), log=str(s["log"]), **kw), gpu

            s["emit"], s["out"] = emit, out

        def phase_a(seat):
            seat["stop"], seat["ctx"] = _kult_prepare(ws, seat["env"], commit, seat["emit"], seat["out"],
                                                      sync_lock=sync_lock)
            if seat["stop"] is not None:
                seat["stage"], seat["gpu"] = seat["stop"]

        run_threads(seats, phase_a)
        good = [s for s in seats if s["ctx"] is not None]
        probed = []
        if good:
            probed = good[0]["ctx"]["kv"]["targets"]
            for s in good[1:]:
                if sorted(s["ctx"]["kv"]["targets"]) != sorted(probed):
                    s["stage"], s["gpu"] = s["out"]("not-run", f"shard-targets-differ:{s['name']}")
                    s["ctx"] = None
            good = [s for s in seats if s["ctx"] is not None]
        catalog_empty = bool(good) and not probed
        if catalog_empty:
            for s in good:
                s["stage"], s["gpu"] = s["out"]("not-run", "catalog-empty", "yes")
            good = []
        plan = kult_shards.assign(probed, spec["costs"], names) if good else [
            {"box": n, "stems": [], "est_s": 0} for n in names]
        with open(log_path, "a", encoding="utf-8") as kl:
            for s, p in zip(seats, plan):
                s["stems"], s["est_s"] = p["stems"], p["est_s"]
                kl.write("KULT-SHARD box=%s stems=%d est_s=%d\n" % (s["name"], len(s["stems"]), s["est_s"]))
                kl.write("KULT-SHARD-STEMS box=%s %s\n" % (s["name"], ",".join(s["stems"])))

        def phase_b(seat):
            if not seat["stems"]:
                seat["stage"], seat["gpu"] = _result("pass", "", exit_=0, wall_s=int(time.time() - t0),
                                                      log=str(seat["log"])), "yes"
                return
            seat["stage"], seat["gpu"] = _kult_execute(
                seat["ctx"], commit, f"kult-{commit[:12]}-{seat['slug']}", _kult_cargo_args(seat["stems"]),
                seat["emit"], seat["out"], seat["log"])

        run_threads([s for s in good], phase_b)
    shards = [{"box": s["name"], "exec_id": gpu_target.exec_id(s["env"].get("LAIATH_GPU_EXEC")), "stems": s["stems"],
               "est_s": s["est_s"], "stage": s["stage"], "gpu": s["gpu"]} for s in seats]
    stage, gpu = kult_shards.merge(shards, probed, int(time.time() - t0), str(log_path))
    if catalog_empty and stage["result"] == "not-run" and stage["reason"].endswith(":catalog-empty"):
        stage["reason"] = "catalog-empty"
    with open(log_path, "a", encoding="utf-8") as kl:
        for s in seats:
            kl.write("===== KULT-SHARD-LOG box=%s =====\n" % s["name"])
            kl.write(s["log"].read_text(encoding="utf-8", errors="replace"))
    return stage, gpu


def kult_remote_main(argv) -> int:
    """`kult-remote --test <stem> -- <cargo test args>`: one kult binary on the remote box, working tree synced."""
    if "--" in argv:
        i = argv.index("--")
        head_args, rest = argv[:i], argv[i + 1:]
    else:
        head_args, rest = argv, []
    stem = head_args[head_args.index("--test") + 1] if "--test" in head_args[:-1] else ""
    if not stem:
        print("kult-remote: --test <stem> required", file=sys.stderr)
        return 2
    env = dict(os.environ)
    if not _remote_exec(env):
        print("kult-remote: LAIATH_GPU_EXEC is not set to a remote box", file=sys.stderr)
        return 2
    ws = SCRIPTS.parent.parent
    import validation_status as vs
    tree = vs._snapshot_one(ws, list(remote_test.CONTAINER_ROOTS))
    head = _git_out(ws, "rev-parse", "HEAD")
    commit, source = "", "head"
    if tree:
        if tree == _git_out(ws, "rev-parse", "HEAD^{tree}"):
            commit = head
        else:
            commit, source = vs._snapshot_commit(ws, tree), "working-tree"
    if not commit:
        print("KULT-REMOTE not-run snapshot-failed", flush=True)
        return 2
    print(f"KULT-REMOTE commit={commit} source={source}", flush=True)
    cargo_args = ["-p", "laiath-kernels", "--features", "sycl", "--test", stem, "--"] + rest
    import laiath_tmp
    logs = laiath_tmp.task_dir(ws) / "kult-remote"
    stage, _gpu = _kult_remote(ws, logs, lambda line: print(line, flush=True), env, commit,
                               f"kult-{commit[:12]}-{stem}", cargo_args)
    print(f"KULT-REMOTE result={stage['result']} reason={stage['reason']}", flush=True)
    if stage["result"] == "infra-interrupted":
        return 255
    if stage["result"] == "not-run":
        return 2
    return stage["exit"] if stage["exit"] is not None else 1


def run_stages(ws, logs_dir, log_cb, *, base_env, pr_review, kult_exempt, gpu_probe, kult_boxes=None) -> dict:
    ws = Path(ws)
    env = dict(base_env)
    if not pr_review:
        env.pop("NoDefaultCurrentDirectoryInExePath", None)
    stages = {}
    has_cargo = shutil.which("cargo", path=env.get("PATH")) is not None
    crates = t1_crates(ws)
    if not has_cargo:
        stages["t1"] = _result("not-run", "toolchain-absent:cargo")
    elif not crates:
        stages["t1"] = _result("not-run", "catalog-empty")
    else:
        args = []
        for c in crates:
            args += ["-p", c]
        stages["t1"] = _run_cargo_stage("t1", args + ["--lib"], ws, logs_dir, log_cb, env)
    gpu = "no"
    if kult_exempt:
        stages["kult"] = _result("exempt", kult_exempt)
    elif kult_boxes:
        stages["kult"], gpu = _run_kult_multi(ws, logs_dir, log_cb, env, kult_boxes)
    elif _remote_exec(env):
        stages["kult"], gpu = _run_kult_remote(ws, logs_dir, log_cb, env)
    elif not _gpu_present(gpu_probe, env):
        stages["kult"] = _result("not-run", "no-gpu")
    else:
        gpu = "yes"
        targets = kult_targets(ws)
        if shutil.which("icpx", path=env.get("PATH")) is None:
            stages["kult"] = _result("not-run", "toolchain-absent:icpx")
        elif not has_cargo:
            stages["kult"] = _result("not-run", "toolchain-absent:cargo")
        elif not targets:
            stages["kult"] = _result("not-run", "catalog-empty")
        else:
            args = ["-p", "laiath-kernels", "--features", "sycl"]
            for t in targets:
                args += ["--test", t]
            # GPU tests share one process-global SYCL runtime (one dispatch thread,
            # unlocked init: sycl/gpu_runtime.cpp laiath_gpu_init); parallel test
            # threads give alloc failures, wrong bits and SIGSEGV (laiath/README.md).
            args += ["--", "--test-threads=1"]
            stages["kult"] = _run_cargo_stage("kult", args, ws, logs_dir, log_cb, env)
    return {"stages": stages, "gpu": gpu, "impl": IMPL}


def partial_cmds(stage, failed_tests, ws) -> list:
    """One cargo command per crate (t1) or test binary stem (kult) that has a failed test."""
    groups = {}
    for name in failed_tests or []:
        if "::" not in name:
            continue
        stem, test = name.split("::", 1)
        groups.setdefault(stem, []).append(test)
    cwd = str(Path(ws) / "laiath")
    out = []
    for stem, tests in groups.items():
        if stage == "t1":
            crate = stem.replace("_", "-")
            argv = ["cargo", "test", "-p", crate, "--lib", "--"] + tests + ["--exact"]
        elif stage == "kult" and _remote_exec(os.environ):
            out.append({"crate": stem, "cwd": str(Path(ws)), "env": {},
                        "argv": [sys.executable, ".laiath/scripts/repo_ult_stages_local.py", "kult-remote",
                                 "--test", stem, "--"] + tests + ["--exact", "--test-threads=1"]})
            continue
        elif stage == "kult":
            crate = stem
            argv = ["cargo", "test", "-p", "laiath-kernels", "--features", "sycl", "--test", stem, "--"] \
                + tests + ["--exact", "--test-threads=1"]
        else:
            continue
        out.append({"crate": crate, "argv": argv, "cwd": cwd, "env": {}})
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "kult-remote":
        sys.exit(kult_remote_main(sys.argv[2:]))
    print("usage: repo_ult_stages_local.py kult-remote --test <stem> -- <cargo test args>", file=sys.stderr)
    sys.exit(2)
