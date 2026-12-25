#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Repo-wide ULT at the final result gate: reader, CLI, refusals, applicability, record writer.

Contracts: .laiath/tasks/10-30-repo-wide-ult-at-gate/plan.md C-1..C-4, C-9.
Top-level imports are stdlib only and importing has no side effect; validation_status and
repo_ult_stages_local (the in-repo stages) are imported lazily inside the functions that need them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RECORD_FILE = "repo-ult-runs.jsonl"
SCHEMA = "laiath.repo-ult/v1"
GREEN_STATES = ("green", "exempt")
# User ruling 2026-12-18 (task 12-18-skip-repo-ult): finish needs no repo-ult record. summary.gate_clear
# (validation_status.py), check-gate-enforcer.py and check_verdict.py read this at call time; set False to restore
# the repo-ult finish gate. The `repo-ult` subcommand and its record stay available (pr-review, by hand).
REPO_ULT_SKIPPED = True
LOCK_REL = "ci-reports/.repo-ult.lock"
TESTSET_FILE = "validation-testset.yaml"
STAGE_NAMES = ("t1", "kult")
# The Kernel ULT builds and tests laiath/ crates, and laiath-test-macros/build.rs:20 compiles workloads/test_markers.yaml
# into them: a diff with no committed change under these paths cannot change its result, so that stage is `exempt`
# (not run on this box) and the gate rests on T1 (repo-wide-ult-gate.md).
KULT_DEPS = ("laiath/", "workloads/test_markers.yaml")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEXQ = re.compile(r"^[0-9a-f]{12,40}$")


# ---------------------------------------------------------------- reader (C-1)

def _records(task_dir) -> list[dict]:
    p = Path(task_dir) / RECORD_FILE
    out: list[dict] = []
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def latest_at(task_dir, head) -> dict | None:
    """Last `full` record whose 40-hex head matches `head` (12+ char prefix allowed), else the last `exempt`.

    With no such record, the newest green `full` record of an ancestor head whose delta to `head` touches no
    repo-ult input is returned as a copy with `carried_from` (never for pr-review; any git error: None)."""
    q = str(head or "").strip().lower()
    if not _HEXQ.match(q):
        return None
    rec = _latest_exact(task_dir, q)
    return rec if rec is not None else _carried(task_dir, q)


def _carried(task_dir, q: str) -> dict | None:
    try:
        if _is_pr_review(Path(task_dir)):
            return None
        repo = _repo_root(Path(task_dir))
        rc, full = _git(repo, "rev-parse", "--verify", "--quiet", f"{q}^{{commit}}")
        if rc != 0 or not _HEX40.match(full):
            return None
        cands = [r for r in _records(task_dir) if r.get("schema") == SCHEMA and r.get("kind") == "full"
                 and r.get("outcome") == "green" and isinstance(r.get("head"), str) and _HEX40.match(r["head"])]
        for rec in reversed(cands):
            rh = rec["head"]
            if rh == full:
                continue
            if _git(repo, "merge-base", "--is-ancestor", rh, full)[0] != 0:
                continue
            if _input_changes(repo, rh, full) == []:
                carried = dict(rec)
                carried["carried_from"] = rh
                return carried
        return None
    except Exception:  # noqa: BLE001 - any git/IO/import failure means no carry
        return None


def _latest_exact(task_dir, q: str) -> dict | None:
    full = exempt = None
    for rec in _records(task_dir):
        if rec.get("schema") != SCHEMA:
            continue
        rh = rec.get("head")
        if not isinstance(rh, str) or not _HEX40.match(rh) or not rh.startswith(q):
            continue
        kind = rec.get("kind")
        if kind == "full":
            full = rec
        elif kind == "exempt":
            exempt = rec
    return full if full is not None else exempt


def _full_at(task_dir, head) -> list[dict]:
    """All `full` records whose 40-hex head matches `head` (same rule as latest_at), in file order."""
    q = str(head or "").strip().lower()
    if not _HEXQ.match(q):
        return []
    out = []
    for rec in _records(task_dir):
        rh = rec.get("head")
        if (rec.get("schema") == SCHEMA and rec.get("kind") == "full" and isinstance(rh, str)
                and _HEX40.match(rh) and rh.startswith(q)):
            out.append(rec)
    return out


def state_at(task_dir, head) -> str:
    rec = latest_at(task_dir, head)
    if rec is None:
        return "missing"
    return str(rec.get("outcome") or "missing")


# ---------------------------------------------------------------- outcome (C-2)

def _stage_ok(name: str, st: dict | None) -> bool:
    """A stage counts toward green when it passed; the kult stage also when it was exempt (not required)."""
    r = (st or {}).get("result")
    return r == "pass" or (name == "kult" and r == "exempt")


def _outcome(stages: dict, run_reason: str = "") -> str:
    if run_reason:
        return "not_green"
    results = [(stages.get(s) or {}).get("result") for s in STAGE_NAMES]
    if all(_stage_ok(s, stages.get(s)) for s in STAGE_NAMES):
        return "green"
    if any(r == "fail" for r in results):
        return "fail"
    return "not_green"


def _exit_code(outcome: str) -> int:
    return {"green": 0, "exempt": 0, "fail": 1}.get(outcome, 5)


# ---------------------------------------------------------------- git helpers

def _git(repo: Path, *args: str) -> tuple[int, str]:
    r = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout.rstrip()


def _repo_root(task_dir: Path) -> Path:
    wt = _task_worktree(task_dir)
    if wt is not None:
        return wt
    rc, out = _git(task_dir, "rev-parse", "--show-toplevel")
    root = Path(out) if rc == 0 and out else task_dir
    # A task whose code lives in a git worktree of the same repository: run from that worktree (the cwd), as every
    # other validation_status subcommand does (common.paths.get_repo_root), not on the main checkout that holds the
    # task dir (12-11 t234: REPO-ULT-REFUSED not-gate-ready at the main checkout's HEAD).
    crc, cwd_top = _git(Path.cwd(), "rev-parse", "--show-toplevel")
    if rc == 0 and crc == 0 and cwd_top and Path(cwd_top).resolve() != root.resolve():
        r1, c1 = _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
        r2, c2 = _git(Path(cwd_top), "rev-parse", "--path-format=absolute", "--git-common-dir")
        if r1 == 0 and r2 == 0 and c1 and Path(c1).resolve() == Path(c2).resolve():
            return Path(cwd_top)
    return root


def _task_worktree(task_dir: Path) -> Path | None:
    """The task's code worktree (`task.json` `worktree_path`) when its HEAD is the head `validation-status.json`
    records, else None (the task dir's own checkout is used). A task dir that lives only in the main checkout
    while its code is committed in a worktree otherwise measures the main checkout's HEAD (HG-004)."""
    try:
        tj = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
        wp = tj.get("worktree_path") if isinstance(tj, dict) else None
        if not isinstance(wp, str) or not wp.strip():
            return None
    except (OSError, ValueError):
        return None
    wt = Path(wp.strip())
    if not wt.is_dir():
        return None
    try:
        vs = json.loads((Path(task_dir) / "validation-status.json").read_text(encoding="utf-8"))
        recorded = str((vs.get("head_commit") if isinstance(vs, dict) else "") or "").strip().lower()
    except (OSError, ValueError):
        recorded = ""
    head = _head(wt).lower()
    ok = len(recorded) >= 7
    if ok and head and head.startswith(recorded):
        return wt
    if ok and _head(Path(task_dir)).lower().startswith(recorded):
        return None
    # neither checkout matches the recorded head (a fresh commit in the worktree, head_commit not yet rewritten)
    print(f"REPO-ULT-ROOT worktree={wt} head={head[:12]} recorded={recorded[:12] or 'none'} reason=no-match",
          file=sys.stderr)
    return wt


def _head(repo: Path) -> str:
    rc, out = _git(repo, "rev-parse", "HEAD")
    return out if rc == 0 else ""


def _tree(repo: Path) -> str:
    rc, out = _git(repo, "rev-parse", "HEAD^{tree}")
    return out if rc == 0 else ""


def _dirty_paths(repo: Path) -> list[str]:
    rc, out = _git(repo, "status", "--porcelain", "--untracked-files=all", "--", "laiath", "workloads")
    if rc != 0:
        return []
    return [ln[3:] for ln in out.splitlines() if ln.strip()]


# ---------------------------------------------------------------- applicability (C-4)

def _derived_base(repo: Path, task_dir: Path) -> tuple[str | None, str]:
    try:
        tj = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "none"
    if not isinstance(tj, dict):
        return None, "none"
    import task_base as tb  # stdlib-only sibling; lazy like the other sibling imports
    if tb.FIELD in tj:
        # the recorded base wins; any failure is a stop (None -> full run, never exempt)
        try:
            rec = tj[tb.FIELD]
            return tb.observe(repo, rec), f"recorded:{rec.get('how')}"
        except Exception:  # noqa: BLE001 - BaseStop or any git/IO/shape failure
            return None, "stop"
    head = _head(repo)
    bb = tj.get("base_branch")
    if bb:
        rc, out = _git(repo, "merge-base", "HEAD", str(bb))
        if rc == 0 and out and out != head:
            return out, "merge-base"
    ts = tj.get("createdTs")
    if ts:
        rc, out = _git(repo, "rev-list", "-1", "--first-parent", f"--before={ts}", "HEAD")
        if rc == 0 and out:
            return out.splitlines()[0], "created"
    return None, "none"


def resolve_base(repo: Path, task_dir: Path) -> tuple[str | None, str]:
    """(sha|None, src). The env base only widens: used when it is an ancestor of the derived base."""
    derived, src = _derived_base(repo, task_dir)
    env = os.environ.get("LAIATH_VALIDATION_BASE")
    if env:
        rc, esha = _git(repo, "rev-parse", "--verify", "--quiet", f"{env}^{{commit}}")
        if rc == 0 and esha:
            if derived is None:
                return esha, "env"
            rc2, _ = _git(repo, "merge-base", "--is-ancestor", esha, derived)
            if rc2 == 0:
                return esha, "env"
    return derived, src


# The repo-ult input set is the T1 read set (lib tests read md under laiath/ and files under docs/ and tools/),
# not the `required` default-deps floor; applicability and the green carry (latest_at) share it.
REPO_ULT_INPUTS = ["laiath/**", "workloads/**", "docs/**", "tools/**"]
REPO_ULT_INPUTS_EXCLUDE = ["doctor/**"]


def _input_specs() -> list[str]:
    import validation_status as vs
    return vs._pathspecs(REPO_ULT_INPUTS, REPO_ULT_INPUTS_EXCLUDE)


def _docs_md(p: str) -> bool:
    return p.startswith("docs/") and p.endswith(".md")


def _input_changes(ws: Path, a: str, b: str) -> list[str] | None:
    """Input paths changed between a and b; a docs/**/*.md that no file under laiath/ names (by basename, at b)
    is dropped. None on a diff error; any grep error keeps every docs md (fail closed)."""
    rc, out = _git(ws, "diff", "--name-only", "--no-renames", a, b, "--", *_input_specs())
    if rc != 0:
        return None
    paths = sorted({ln for ln in out.splitlines() if ln.strip()})
    docs = [p for p in paths if _docs_md(p)]
    if not docs:
        return paths
    try:
        names = sorted({p.rsplit("/", 1)[-1] for p in docs})
        rc, out = _git(ws, "grep", "-h", "-o", "-F", *[x for n in names for x in ("-e", n)], b, "--", "laiath")
        if rc not in (0, 1):
            return paths
        named = set(out.splitlines())
        return [p for p in paths if not _docs_md(p) or p.rsplit("/", 1)[-1] in named]
    except Exception:  # noqa: BLE001 - fail closed
        return paths


def applicability(repo: Path, task_dir: Path) -> dict:
    base, src = resolve_base(repo, task_dir)
    changed: list[str] = []
    if base is not None:
        got = _input_changes(repo, base, "HEAD")
        if got is None:
            base, src = None, "none"  # a diff error is never read as exempt
        else:
            changed = got
    exempt = base is not None and not changed
    kult = base is not None and not any(p.startswith(KULT_DEPS) and not p.endswith(".md") for p in changed)
    return {"base": base, "base_src": src, "changed": changed, "applicability": "exempt" if exempt else "full",
            "kult": "exempt" if kult else "required"}


# ---------------------------------------------------------------- lock

def _try_lock(fd: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _take_lock(repo: Path) -> int | None:
    p = repo / LOCK_REL
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_RDWR | os.O_CREAT)
    if _try_lock(fd):
        return fd
    os.close(fd)
    return None


# ---------------------------------------------------------------- helpers used by main

_LAST_GATE_STATUS: dict | None = None  # the status `_gate_ready` last computed; read by the refusal text only


def _gate_ready(task_dir: Path, repo: Path) -> bool:
    global _LAST_GATE_STATUS
    import validation_status as vs
    testset = vs._load_testset(task_dir)
    status = vs._compute_status(task_dir, repo, testset)
    _LAST_GATE_STATUS = status
    return bool(status["summary"]["gate_ready"])


def _not_ready_detail(status: dict | None) -> str:
    """What keeps a recomputed status from being gate-ready: blocking cases, lint/key-edit counts, ext sources."""
    if not isinstance(status, dict):
        return ""
    entries = [e for groups in (status.get("taxonomy") or {}).values() for lst in groups.values() for e in lst]
    items: list[str] = []
    for e in entries:
        state, cid = e.get("state"), e.get("id")
        if state == "stale":
            items.append(f"{cid} stale({'+'.join(str(r) for r in e.get('stale_reasons') or [])})")
        elif state == "not_run":
            items.append(f"{cid} not_run")
        elif e.get("last_outcome") != "PASS":
            items.append(f"{cid} {e.get('last_outcome')}")
        elif (e.get("fresh_pass_count") or 0) < (e.get("passes_needed") or 1):
            items.append(f"{cid} passes {e.get('fresh_pass_count') or 0}/{e.get('passes_needed') or 1}")
    out = ""
    if items:
        more = f", +{len(items) - 8} more" if len(items) > 8 else ""
        out += "; blocking: " + ", ".join(items[:8]) + more
    lint = status.get("lint_errors") or []
    if lint:
        out += f"; lint_errors={len(lint)}"
    key_edits = (status.get("summary") or {}).get("key_edits") or []
    if key_edits:
        out += "; key_edits=" + ",".join(str(k) for k in key_edits)
    return out


def _summary_file_view(task_dir: Path) -> tuple[str, str]:
    """(gate_ready, head12) as `<task>/validation-status.json` states them; `none` for missing or unreadable."""
    try:
        data = json.loads((task_dir / "validation-status.json").read_text(encoding="utf-8"))
        gr = (data.get("summary") or {}).get("gate_ready")
        head = data.get("head_commit")
        return ("none" if gr is None else str(gr)), (str(head)[:12] if head else "none")
    except (OSError, ValueError, AttributeError):
        return "none", "none"


def _rebuild(task_dir: Path) -> None:
    import types
    import validation_status as vs
    vs.cmd_build(types.SimpleNamespace(task_dir=str(task_dir)))


def _child_note_from(mod):
    """Adapt validation_status._note_child(pid, start, phase) to the stage surface (pid, phase); None when absent."""
    fn = getattr(mod, "_note_child", None)
    if fn is None:
        return None
    return lambda pid, phase: fn(pid, mod._proc_start(pid) if pid else "", phase)


def _stages():
    """(repo_ult_stages_local module, ""): the in-repo T1 and Kernel ULT stages."""
    import repo_ult_stages_local
    return repo_ult_stages_local, ""


def _run_cmd(cmd: dict, log_path: Path, task_dir: Path) -> int:
    """Run one partial command, output to log_path. Bounded: a single subprocess, no loop."""
    rus, _ = _stages()
    note = rus.child_note
    import child_env
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (cmd.get("env") or {}).items()})
    # FIX11b: scrub after the merge so a full bat_env() inside cmd["env"] cannot re-add a dropped name (pr-review only)
    env = child_env.for_task(task_dir, env)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as fh:
        try:
            proc = subprocess.Popen([str(a) for a in cmd["argv"]], cwd=str(cmd.get("cwd") or "."), env=env,
                                    stdout=fh, stderr=subprocess.STDOUT)
        except OSError as e:
            fh.write(f"spawn-error: {e}\n".encode())
            return 127
        note(proc.pid, "partial")
        try:
            rc = proc.wait()
        finally:
            note(0, "")
    return rc


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append(task_dir: Path, rec: dict) -> Path:
    p = task_dir / RECORD_FILE
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


def _rel(repo: Path, p: Path) -> str:
    try:
        return p.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _refuse(token: str, text: str) -> int:
    print(f"REPO-ULT-REFUSED {token}: {text}")
    return 6


def _final(outcome: str, head: str, kind: str, gpu: str, reason: str, rec_rel: str) -> int:
    print(f"REPO-ULT {outcome} head={head[:12]} kind={kind} gpu={gpu} reason={reason} record={rec_rel}")
    return _exit_code(outcome)


def _first_reason(stages: dict) -> str:
    for s in STAGE_NAMES:
        st = stages.get(s) or {}
        if not _stage_ok(s, st):
            return str(st.get("reason") or st.get("result") or f"{s}:missing")
    return ""


# ---------------------------------------------------------------- full / exempt / partial / show-base

def _show_base(repo: Path, task_dir: Path) -> int:
    a = applicability(repo, task_dir)
    print(f"REPO-ULT-BASE {a['base'] or 'none'} src={a['base_src']} changed={len(a['changed'])} "
          f"applicability={a['applicability']}")
    for p in a["changed"][:10]:
        print(f"REPO-ULT-CHANGED {p}")
    if a["base"]:
        rc, out = _git(repo, "diff", "--name-only", "--no-renames", a["base"], "HEAD", "--", *_input_specs())
        for p in sorted(set(out.splitlines()) - set(a["changed"])) if rc == 0 else []:
            print(f"REPO-ULT-UNREAD {p}")
    print(f"REPO-ULT-KULT {a['kult']}")
    rec = latest_at(task_dir, _head(repo))
    carried = (rec or {}).get("carried_from")
    if carried:
        print(f"REPO-ULT-CARRY from={str(carried)[:12]} to={_head(repo)[:12]}")
    else:
        print("REPO-ULT-CARRY none")
    return 0


def _partial_box_overlay(cmd: dict, stem_box: dict, registered: dict) -> None:
    """Run a kult partial cmd on the box whose shard ran its stem; primary when that box is no longer registered."""
    stem = cmd.get("crate")
    b = stem_box.get(stem)
    if not b:
        return
    if b in registered:
        import gpu_target
        cmd["env"] = {**(cmd.get("env") or {}), **{k: registered[b].get(k, "") for k in gpu_target.KEYS}}
        print(f"REPO-ULT-PARTIAL-BOX stem={stem} box={b}")
    else:
        print(f"REPO-ULT-PARTIAL-BOX stem={stem} box={b} unregistered -> primary")


def _partial(repo: Path, task_dir: Path) -> int:
    head = _head(repo)
    rec = latest_at(task_dir, head)
    if rec is None or rec.get("outcome") != "fail":
        return _refuse("partial-no-fail", "the latest record at HEAD is not a fail; --partial proves a fix of a recorded fail")
    rus, _ = _stages()
    fd = _take_lock(repo)
    if fd is None:
        return _refuse("repo-busy", f"another repo-ult holds {LOCK_REL}; dispatch again after it ends")
    try:
        rus.CHILD_NOTE = _child_note_from(sys.modules.get("__main__"))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        logs = task_dir / "runs" / f"repo-ult-partial-{stamp}"
        crates = 0
        ok = True
        stem_box: dict = {}
        registered: dict = {}
        shards = ((rec.get("stages") or {}).get("kult") or {}).get("shards")
        if rec.get("kult_boxes") and shards:
            import gpu_target
            registered = gpu_target.boxes(task_dir)
            for sh in shards:
                if isinstance(sh, dict) and sh.get("box") and sh["box"] != "-":
                    for st in sh.get("stems") or []:
                        stem_box[st] = sh["box"]
        for s in STAGE_NAMES:
            failed = ((rec.get("stages") or {}).get(s) or {}).get("failed_tests") or []
            if not failed:
                continue
            for cmd in rus.partial_cmds(s, failed, ws=repo):
                if s == "kult":
                    _partial_box_overlay(cmd, stem_box, registered)
                crates += 1
                log = logs / f"{s}-{cmd.get('crate', 'crate')}.log"
                code = _run_cmd(cmd, log, task_dir)
                ok = ok and code == 0
                print(f"REPO-ULT-PARTIAL stage={s} crate={cmd.get('crate')} exit={code} log={_rel(repo, log)}")
        if crates == 0:
            print("REPO-ULT-PARTIAL-DONE fail reason=no-failed-tests")
            return 1
        print("REPO-ULT-PARTIAL-DONE pass" if ok else "REPO-ULT-PARTIAL-DONE fail")
        return 0 if ok else 1
    finally:
        _unlock(fd)


def _test_id(t) -> str:
    """`binary::name` of a stage test entry: a dict {binary, name}, or the `crate::test` string
    repo_ult_stages_local emits (its partial_cmds reads the same strings)."""
    if isinstance(t, dict):
        return f"{t.get('binary')}::{t.get('name')}"
    return str(t)


def _stage_lines(stages: dict) -> None:
    for s in STAGE_NAMES:
        st = stages.get(s) or {}
        c = st.get("counts") or {}
        ex = st.get("exit")
        print(f"REPO-ULT-STAGE {s} result={st.get('result', 'not-run')} exit={'-' if ex is None else ex} "
              f"selected={c.get('selected') or c.get('total', 0)} results={c.get('results', 0)} "
              f"missing={c.get('missing', 0)} "
              f"passed={c.get('passed') or c.get('pass', 0)} failed={c.get('failed') or c.get('fail', 0)} xfail={c.get('xfail', 0)} "
              f"quarantined={c.get('quarantined', 0)} unmarked={c.get('unmarked', 0)} "
              f"wall_s={st.get('wall_s', 0)} log={st.get('log', '')}")
    for s in STAGE_NAMES:
        st = stages.get(s) or {}
        for q in st.get("quarantined_tests") or []:
            qd = q if isinstance(q, dict) else {}
            print(f"REPO-ULT-QUARANTINED {s} {_test_id(q)} "
                  f"status={qd.get('status')} reason={qd.get('reason')}")
        for f in st.get("failed_tests") or []:
            print(f"REPO-ULT-FAILED {s} {_test_id(f)}")


def _kult_costs(task_dir: Path) -> dict:
    """Per-stem seconds from the newest `full` record's kult.log; {} when none is readable."""
    import kult_shards
    for rec in reversed(_records(task_dir)):
        if rec.get("schema") != SCHEMA or rec.get("kind") != "full" or not rec.get("logs_dir"):
            continue
        try:
            text = (Path(task_dir) / str(rec["logs_dir"]) / "kult.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        return kult_shards.parse_costs(text)
    return {}


def _full(repo: Path, task_dir: Path, app: dict, head0: str, at_base: bool = False) -> int:
    fd = _take_lock(repo)
    if fd is None:
        return _refuse("repo-busy", f"another repo-ult holds {LOCK_REL}; dispatch again after it ends")
    try:
        prior = [] if at_base else _full_at(task_dir, head0)
        fails = sum(1 for r in prior if r.get("outcome") == "fail")
        if fails == 1:
            print(f"REPO-ULT-RERUN head={head0[:12]} fails=1")
        # debug-graph-5: pr_review keeps NoDefaultCurrentDirectoryInExePath; other tasks drop it (setvars/ocloc)
        pr_review = _is_pr_review(task_dir)
        # the kult exemption is a head-run shortcut like the record-level exempt: never at base, never on pr-review
        kult_exempt = "" if at_base or pr_review or app.get("kult") != "exempt" else (
            f"exempt:no Kernel ULT input change vs {(app['base'] or '')[:12]} ({app['base_src']})")
        kult_spec = None
        env_raw = os.environ.get("LAIATH_KULT_BOXES", "").strip()
        if at_base or kult_exempt:
            if env_raw and env_raw != "off":
                print("REPO-ULT-KULT-BOXES ignored: " + ("at-base" if at_base else "kult exempt"))
        else:
            import gpu_target
            import kult_shards
            boxes_map = gpu_target.boxes(task_dir)
            names, notes, err = kult_shards.resolve_boxes(env_raw, boxes_map, os.environ)
            if err:
                return _refuse("kult-boxes", err)
            for note in notes:
                print(f"REPO-ULT-KULT-BOXES skip {note}")
            if len(names) >= 2:
                kult_spec = {"boxes": [{"name": n, "env": boxes_map[n]} for n in names],
                             "costs": _kult_costs(task_dir), "task_dir": str(task_dir)}

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        logs = task_dir / "runs" / f"repo-ult-{stamp}"
        logs.mkdir(parents=True, exist_ok=True)
        progress = logs / "repo-ult.log"

        def log_cb(line):
            with open(progress, "a", encoding="utf-8") as fh:
                fh.write(str(line).rstrip("\n") + "\n")

        rus, _ = _stages()
        rus.CHILD_NOTE = _child_note_from(sys.modules.get("__main__"))
        try:
            # FIX11b: head run and --at-base run both come through here; bats get the scrubbed env (pr-review only)
            import child_env
            if kult_spec is None:
                res = rus.run_stages(repo, logs, log_cb,
                                     base_env=child_env.for_task(task_dir, dict(os.environ)),
                                     pr_review=pr_review, kult_exempt=kult_exempt,
                                     gpu_probe=Path(__file__).resolve().with_name("gpu_free_mem.py"))
            else:
                res = rus.run_stages(repo, logs, log_cb,
                                     base_env=child_env.for_task(task_dir, dict(os.environ)),
                                     pr_review=pr_review, kult_exempt=kult_exempt,
                                     gpu_probe=Path(__file__).resolve().with_name("gpu_free_mem.py"),
                                     kult_boxes=kult_spec)
        except Exception as e:  # a harness fault is recorded, never green
            empty = {"result": "not-run", "exit": None, "reason": f"harness-error:{type(e).__name__}:{e}",
                     "wall_s": 0, "counts": {}, "failed_tests": [], "quarantined_tests": [], "log": ""}
            res = {"stages": {s: dict(empty) for s in STAGE_NAMES}, "gpu": "no"}
        stages = res.get("stages") or {}

        run_reason = ""
        head1 = _head(repo)
        if head1 != head0:
            _, d = _git(repo, "diff", "--name-only", head0, head1)
            first = d.splitlines()[0] if d.strip() else ""
            run_reason = f"tree-moved:head:{first}"
        else:
            dirty = _dirty_paths(repo)
            if dirty:
                run_reason = f"tree-moved:dirty:{dirty[0]}"
        if not run_reason and fails >= 1 and _outcome(stages, "") == "green":
            last_fail = max(i for i, r in enumerate(prior) if r.get("outcome") == "fail")
            if not any(str(r.get("reason") or "").startswith("confirm-pending:") for r in prior[last_fail + 1:]):
                run_reason = "confirm-pending:after-fail"

        outcome = _outcome(stages, run_reason)
        reason = run_reason or _first_reason(stages)
        gpu = res.get("gpu") or "no"
        rec = {
            "schema": SCHEMA, "ts": _now(), "kind": "full", "head": head0, "tree": _tree(repo) if head1 == head0 else "",
            "outcome": outcome, "reason": reason, "base": app["base"], "base_src": app["base_src"],
            "changed": app["changed"][:10],
            "stages_impl": {"impl": res.get("impl")},
            "gpu": gpu, "stages": stages, "logs_dir": "runs/%s/" % logs.name,
        }
        if at_base:
            rec["at_base"] = True
        shards = (stages.get("kult") or {}).get("shards")
        if shards:
            seen: list = []
            for sh in shards:
                b = sh.get("box") if isinstance(sh, dict) else None
                if b and b != "-" and b not in seen:
                    seen.append(b)
            rec["kult_boxes"] = seen
        _stage_lines(stages)
        path = _append(task_dir, rec)
    finally:
        _unlock(fd)
    _rebuild_safe(task_dir)
    if at_base:
        print(f"REPO-ULT-AT-BASE {outcome} base={head0[:12]} record={_rel(_repo_root(task_dir), path)}")
        return _exit_code(outcome)
    return _final(outcome, head0, "full", gpu, reason, _rel(repo, path))


def _is_pr_review(task_dir: Path) -> bool:
    import task_types
    return task_types.pipeline(task_types.task_type(task_dir)) == "pr-review"


def _at_base(repo: Path, task_dir: Path) -> int:
    """`--at-base`: one `full` record at the merge-base, run in the byte-verified baseline worktree."""
    if _is_pr_review(task_dir):
        # pr-review: the base is the intake merge-base (the sha the scorer reads); the env override never widens it
        import pr_review
        base = str((pr_review.load_intake(task_dir) or {}).get("merge_base") or "")
    else:
        base, _src = resolve_base(repo, task_dir)
    if not base:
        return _refuse("no-base", "no base commit resolves for this task; nothing to run at base")
    rc, sha = _git(repo, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
    if rc != 0 or not sha:
        return _refuse("no-base", f"base {base} is not a commit")
    rc, want_tree = _git(repo, "rev-parse", f"{sha}^{{tree}}")
    for rec in reversed(_full_at(task_dir, sha)):
        if rec.get("at_base") is not True or rc != 0 or rec.get("tree") != want_tree:
            continue  # only a genuine at-base record of this exact tree short-circuits the run
        if rec.get("outcome") in GREEN_STATES or rec.get("outcome") == "fail":
            print(f"REPO-ULT-FRESH {rec.get('outcome')} head={sha[:12]} at_base=1")
            return _exit_code(str(rec.get("outcome")))
    # process start 1/1 (FIX11 seam): the baseline worktree builder; argv list, no shell. It runs only git on the
    # PR's object store (hooks neutralised by its own _pr_env, which appends after the incoming GIT_CONFIG_COUNT=1
    # from the scrub), so it gets the scrubbed env too (identity for non-pr-review tasks).
    import child_env
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve().with_name("baseline_worktree.py")),
                           str(task_dir), "--base", sha],
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=child_env.for_task(task_dir, dict(os.environ)))
    wt = ""
    for ln in proc.stdout.splitlines():
        if ln.startswith("BASELINE_WORKTREE="):
            wt = ln.split("=", 1)[1].strip()
    if proc.returncode != 0 or not wt:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return _refuse("base-worktree", " | ".join(tail) or f"baseline_worktree.py exit {proc.returncode}")
    base_wt = Path(wt)
    app = applicability(base_wt, task_dir)
    return _full(base_wt, task_dir, app, sha, at_base=True)


def _rebuild_safe(task_dir: Path) -> None:
    try:
        _rebuild(task_dir)
    except Exception as e:  # the record is already written; the status file is rebuilt by the next build
        print(f"REPO-ULT-WARN status rebuild failed: {type(e).__name__}: {e}", file=sys.stderr)


def _exempt(repo: Path, task_dir: Path, app: dict, head0: str) -> int:
    base12 = (app["base"] or "")[:12]
    reason = f"no laiath/** or workloads/** change vs {base12} ({app['base_src']})"
    rec = {
        "schema": SCHEMA, "ts": _now(), "kind": "exempt", "head": head0, "tree": _tree(repo),
        "outcome": "exempt", "reason": reason, "base": app["base"], "base_src": app["base_src"],
        "changed": [], "stages_impl": {"impl": None}, "gpu": "n/a",
        "stages": {}, "logs_dir": "",
    }
    path = _append(task_dir, rec)
    _rebuild_safe(task_dir)
    return _final("exempt", head0, "exempt", "n/a", reason, _rel(repo, path))


# ---------------------------------------------------------------- CLI (C-3)

def main(argv=None) -> int:
    global _LAST_GATE_STATUS
    _LAST_GATE_STATUS = None
    ap = argparse.ArgumentParser(prog="validation_status.py repo-ult")
    ap.add_argument("task_dir")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--show-base", action="store_true")
    mode.add_argument("--at-base", action="store_true")
    ap.add_argument("--detach", action="store_true", help="handled by validation_status")
    ap.add_argument("--max", default=None, help="handled by validation_status")
    args = ap.parse_args(argv)

    import child_env
    task_dir = Path(args.task_dir).resolve()
    # the guard checks both resolutions: the working directory (the run itself) and the repo root
    # of this script (how validation_status resolves a relative task path)
    refusal = child_env.refusal_line(task_dir, os.environ)
    if not refusal and not Path(args.task_dir).is_absolute():
        refusal = child_env.refusal_line(Path(__file__).resolve().parents[2] / args.task_dir, os.environ)
    if not task_dir.is_dir():
        if refusal and not args.show_base:
            print(refusal)
            return 6
        print(f"repo-ult: task dir not found: {task_dir}", file=sys.stderr)
        return 1
    repo = _repo_root(task_dir)

    if args.show_base:
        return _show_base(repo, task_dir)

    if refusal:
        print(refusal)
        return 6

    if not (task_dir / TESTSET_FILE).is_file():
        return _refuse("no-testset", f"{TESTSET_FILE} not found; a task without a testset has no gate and no repo-wide run")

    # PROTECTED-EDIT repo_ult: the recorded run env (PATH for ocloc etc.) must reach --partial and --at-base too
    import pr_run_env
    if _is_pr_review(task_dir):
        pr_run_env.apply(task_dir, os.environ)
    import gpu_target
    gpu_target.apply(task_dir, os.environ)  # per-task GPU target (skips pr-review; env set at launch wins)

    if args.partial:
        return _partial(repo, task_dir)

    if args.at_base:
        return _at_base(repo, task_dir)

    pr_review = _is_pr_review(task_dir)
    if pr_review:
        # the task dir resolves through the review worktree's junction to the main checkout: measure the
        # pinned review worktree (the PR head), not the main checkout
        import pr_review as _prr
        intake = _prr.load_intake(task_dir) or {}
        wt = intake.get("worktree")
        if not wt or not intake.get("head_sha"):
            return _refuse("intake-missing", "no pr-intake.json worktree/head_sha; run the R0 intake first")
        repo = Path(str(wt))
        if not repo.is_dir() or _head(repo) != intake["head_sha"]:
            return _refuse("head-mismatch", f"review worktree HEAD is not the pinned PR head {str(intake['head_sha'])[:12]}")
        # PROTECTED-EDIT repo_ult: a head run needs the recorded run-confirm for this head (RT-10)
        ok, detail = pr_run_env.run_confirmed(task_dir)
        if not ok:
            return _refuse("run-unconfirmed", detail)

    head0 = _head(repo)
    rec = latest_at(task_dir, head0)
    if rec is not None and rec.get("outcome") in GREEN_STATES:
        print(f"REPO-ULT-FRESH {rec.get('outcome')} head={head0[:12]}")
        return 0
    if sum(1 for r in _full_at(task_dir, head0) if r.get("outcome") == "fail") >= 2:
        return _refuse("fail-final", "a second fail at HEAD is final until a commit; send it to debug")
    if pr_review:
        print("REPO-ULT-GATE skipped=pr-review")
    elif not _gate_ready(task_dir, repo):
        file_gr, file_head = _summary_file_view(task_dir)
        return _refuse(
            "not-gate-ready",
            f"recomputed gate_ready is false at {head0[:12]} (summary file: gate_ready={file_gr} file_head={file_head}); "
            f"finish the tier sweeps first{_not_ready_detail(_LAST_GATE_STATUS)}",
        )

    app = applicability(repo, task_dir)
    if app["applicability"] == "exempt" and pr_review:
        print("REPO-ULT-EXEMPT skipped=pr-review")
    elif app["applicability"] == "exempt":
        if any(r.get("kind") == "full" and r.get("schema") == SCHEMA and r.get("head") == head0 for r in _records(task_dir)):
            return _refuse("exempt-after-full", "a full record exists at HEAD; an exempt record would never supersede it")
        return _exempt(repo, task_dir, app, head0)

    dirty = _dirty_paths(repo)
    if dirty:
        return _refuse("dirty-tree", f"laiath/ or workloads/ has uncommitted or untracked files (first: {dirty[0]}); commit first")
    return _full(repo, task_dir, app, head0)


if __name__ == "__main__":
    sys.exit(main())
