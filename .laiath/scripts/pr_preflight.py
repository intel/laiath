#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`pr_preflight`: the single gap list of a pr-review task, and the closed set of questions that may reach the user.

  check <task> --for r1|r4        prints `ASK <id> <question>` (a user decision) and `GAP <id> <detail> | fix: <how>`
                                  (an environment problem), then `PREFLIGHT ok=<0|1> asks=<n> gaps=<n>`;
                                  exit 0 iff no ASK (r1) / no ASK and no GAP (r4). r4 writes pr-run-env.json first.
  fix <task>                      runs only the listed remedies (pip --no-user, submodule init, cargo fetch --locked,
                                  the model_source.py quant intake), then re-checks r4
  confirm <task> --answer confirm|decline --quote <text> --source ask|start-prompt
  target <task> --answer <words>  maps the user's target-box words (local | alias | remote:<x>) to an exec spec, runs
                                  host_ready.py check --exec <spec>; refuses (exit 2) an invalid answer, exit 3 when
                                  a non-local box gives no ok probe item
  publish-confirm <task> --answer allow|decline --quote <text> --source ask|start-prompt|headless
                                  records the fix-publish answer (pr-publish-confirm.json, bound to PR number + head)
  env <task>                      writes pr-run-env.json (schema laiath.pr-run-env/v1)

Only ASK_IDS may ask the user; every other problem is a GAP. Standard library only.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import child_env  # noqa: E402
import exec_adapter  # noqa: E402
import gguf_header  # noqa: E402
import model_source  # noqa: E402
import oneapi_env  # noqa: E402
import pr_run_env  # noqa: E402

TRUSTED_ROOT = SCRIPTS_DIR.parent.parent
ASK_IDS = ("run-confirm", "model-source", "gguf-source", "config-source", "target-box", "fix-publish")
QUANT_TYPES = {"q4-k-m": 15, "q5-k-m": 17, "q8-0": 7}
_QUANT_RE = re.compile(r"quant-(q4-k-m|q5-k-m|q8-0)", re.I)
_JSON_TOKEN = re.compile(r"[\w./-]+\.json")
LOCKED_MSG = "--locked was passed"
LOCK_FIX = "none (PR lock out of date: a PR finding)"
PIP_ARGV = [sys.executable, "-m", "pip", "install", "--no-user", "pyyaml", "jsonschema"]
CARGO_ARGV = ["cargo", "fetch", "--locked"]


def _one_line(s) -> str:
    return " ".join(str(s).split())


def _read_json(p: Path):
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _write_json(p: Path, data: dict) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, p)


def _run(argv, cwd=None, env=None, timeout=1800):
    """(rc, combined output); a missing program is rc 127. The one place that spawns a process."""
    try:
        p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        return 127, str(e)
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _find_tool(name: str):
    """(absolute path | None, on_path): PATH, then oneapi_env.TOOLCHAIN_DIRS, then the Windows oneAPI install dirs."""
    found = shutil.which(name)
    if found:
        return found, True
    for d in oneapi_env.TOOLCHAIN_DIRS:
        found = shutil.which(name, path=os.path.expandvars(d))
        if found:
            return found, False
    pf = os.environ.get("ProgramFiles(x86)")
    if os.name == "nt" and pf:
        base = pf.replace("\\", "/") + "/Intel/oneAPI"
        for pat in (f"{base}/*/latest/bin/{name}.exe", f"{base}/*/latest/bin/*/{name}.exe"):
            hits = sorted(glob.glob(pat))
            if hits:
                return hits[0], False
    return None, False


def _intake(task_dir: Path) -> dict:
    import pr_review

    return pr_review.load_intake(task_dir) or {}


def _git_files(wt: str) -> set:
    rc, out = _run(["git", "-C", wt, "ls-files"], timeout=120)
    if rc != 0:
        return set()
    return {ln.rsplit("/", 1)[-1] for ln in out.splitlines() if ln.strip()}


def _tools(names=("ocloc", "sycl-ls", "cargo")) -> dict:
    return {n: _find_tool(n) for n in names}


def _prepend_dirs(tools: dict) -> list:
    out = []
    for path, on_path in tools.values():
        if path and not on_path:
            d = str(Path(path).parent)
            if d not in out:
                out.append(d)
    return out


def _env_with_path(env: dict, dirs) -> dict:
    env = dict(env)
    if dirs:
        pkey = next((k for k in env if k.upper() == "PATH"), "PATH")
        env[pkey] = os.pathsep.join(list(dirs) + [p for p in str(env.get(pkey, "")).split(os.pathsep) if p])
    return env


# ---------------------------------------------------------------------------------------------- env record

def _host_target(task_dir: Path) -> dict:
    hr = _read_json(task_dir / "host-ready.json") or {}
    t = hr.get("target")
    return t if isinstance(t, dict) else {}


# host_ready.py build_record checks these on the controller, not through the probe.
CONTROLLER_ITEMS = ("git", "ssh")


def _has_ok_item(task_dir: Path) -> bool:
    hr = _read_json(task_dir / "host-ready.json") or {}
    return any(isinstance(i, dict) and i.get("status") == "ok" and i.get("id") not in CONTROLLER_ITEMS
               for i in hr.get("items") or [])


_ALIAS_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.@-]*$")


def _target_spec(words: str):
    """The exec spec a target-box answer maps to, or None when it is not a valid answer."""
    w = (words or "").strip()
    if w.lower() == "local":
        return "local"
    if w.startswith("remote:"):
        rest = w[len("remote:"):]
        return w if rest and not rest.startswith("-") and not any(c.isspace() for c in rest) else None
    return "remote:" + w if _ALIAS_RE.match(w) else None


def target(task_dir, words: str) -> int:
    """Records the target box named by the user's words through host_ready.py check --exec; refuses an invalid answer."""
    task_dir = Path(task_dir)
    spec = _target_spec(words)
    if spec is None:
        print(f"PR-TARGET-REFUSED {json.dumps(words)}: answer local or an ssh alias")
        return 2
    rc, out = _run([sys.executable, str(SCRIPTS_DIR / "host_ready.py"), "check", "--task", str(task_dir),
                    "--exec", spec])
    if out:
        print(out.rstrip("\n"))
    path = task_dir / "host-ready.json"
    hr = _read_json(path) if rc == 0 else None
    if hr is None or not isinstance(hr.get("target"), dict):
        print(f"PR-TARGET-FAILED rc={rc}")
        return 2
    hr["target"]["answer"] = words
    path.write_text(json.dumps(hr, indent=2) + "\n", encoding="utf-8", newline="\n")
    t = hr["target"]
    print(f"PR-TARGET exec={t.get('exec')} ref={t.get('ref')} answer={json.dumps(words)}")
    if t.get("exec") != "local" and not _has_ok_item(task_dir):
        print(f"PR-TARGET-UNREACHABLE {t.get('ref')}: no probe item ok")
        return 3
    return 0


def _gpu_exec(task_dir: Path):
    t = _host_target(task_dir)
    kind = t.get("exec")
    if not kind or kind == "unnamed":
        return None
    try:
        return exec_adapter.to_gpu_exec({"kind": kind, "ref": t.get("ref")})
    except ValueError:
        return None


# exec=remote hooks: task-local, harness-written scenario scripts (never PR code: they live in the main checkout's
# task dir, which pr_review_checks already treats as trusted_root). The sync runs locally with the caller env (its ssh
# reaches the box); the probe runs on the box from the trusted copy the stage step ships to ~/<TRUSTED_ROOT>.
REMOTE_SYNC = "scenarios/box_stage.py"   # `--sync` prints `SYNCED <sha>` when the box tree of the role has it
REMOTE_PROBE = "scenarios/in_box.sh"     # `-- sycl-ls` runs sycl-ls inside the build image on the box


def _task_hook(task_dir: Path, rel: str):
    """The resolved hook file `rel` of the task when it is a regular file inside the task dir, else None."""
    try:
        td = task_dir.resolve()
        p = (td / rel).resolve()
        p.relative_to(td)
    except (OSError, ValueError):
        return None
    return p if p.is_file() else None


def _remote_hooks(task_dir: Path) -> dict:
    """LAIATH_GPU_SYNC / LAIATH_GPU_PROBE for exec=remote from the task's scenario scripts ({} parts when absent)."""
    out = {}
    sync = _task_hook(task_dir, REMOTE_SYNC)
    if sync is not None:
        out["LAIATH_GPU_SYNC"] = f'"{Path(sys.executable).as_posix()}" "{sync.as_posix()}" --sync'
    probe = _task_hook(task_dir, REMOTE_PROBE)
    if probe is not None:
        try:
            rel = probe.relative_to(TRUSTED_ROOT.resolve()).as_posix()
        except ValueError:
            rel = None
        if rel:
            box_path = f"{TRUSTED_ROOT.resolve().as_posix()}/{rel}"  # relative to the ssh login dir on the box
            out["LAIATH_GPU_PROBE"] = f"bash {shlex.quote(box_path)} -- sycl-ls"
    return out


def write_env(task_dir, tools=None) -> dict:
    task_dir = Path(task_dir)
    tools = _tools() if tools is None else tools
    gx = _gpu_exec(task_dir)
    kind = _host_target(task_dir).get("exec")
    env = {}
    remote = {}
    if gx is not None:
        env["LAIATH_GPU_EXEC"] = gx
        if gx == "local":
            py = Path(sys.executable).as_posix()
            sync = (TRUSTED_ROOT / ".laiath" / "scripts" / "local_sync.py").as_posix()
            env["LAIATH_GPU_SYNC"] = f'"{py}" "{sync}"'
        elif kind == "remote":
            remote = _remote_hooks(task_dir)
            env.update(remote)
    sycl = tools.get("sycl-ls", (None, False))[0]
    if sycl and not (gx is not None and kind == "remote"):  # a controller sycl-ls path means nothing on a remote box
        env["LAIATH_GPU_PROBE"] = Path(sycl).as_posix()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    rec = {
        "schema": pr_run_env.SCHEMA, "env": env, "path_prepend": _prepend_dirs(tools),
        "evidence": {"exec_source": _host_target(task_dir).get("source"), "sycl_ls": sycl,
                     "remote_hooks": sorted(remote) if kind == "remote" else None,
                     "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
    }
    _write_json(task_dir / pr_run_env.FILE, rec)
    return rec


# ---------------------------------------------------------------------------------------------- confirm

def _confirm_state(task_dir: Path, head: str) -> str:
    ok, _ = pr_run_env.run_confirmed(task_dir)
    if ok:
        return "confirmed"
    c = pr_run_env._read(task_dir / pr_run_env.CONFIRM_FILE)
    if (c and c.get("schema") == pr_run_env.CONFIRM_SCHEMA and c.get("answer") == "decline"
            and head and c.get("head_sha") == head):
        return "declined"
    return "absent"


def _fix_round_ok(task_dir: Path, answer: str, quote: str, carried_from) -> str:
    """'' when a fix-round carry of the run-confirm is allowed (RTR-15), else the refusal reason."""
    cur = pr_run_env._read(task_dir / pr_run_env.CONFIRM_FILE)
    if not carried_from:
        return "no carried_from"
    if answer != "confirm":
        return "a decline is never carried"
    if not cur or cur.get("schema") != pr_run_env.CONFIRM_SCHEMA or cur.get("answer") != "confirm":
        return "no current confirm"
    if cur.get("head_sha") != carried_from:
        return "current confirm is for another head"
    if cur.get("quote") != quote:
        return "quote differs from the current confirm"
    fix = _read_json(task_dir / "pr-fix.json")
    if not fix:
        return "no pr-fix.json"
    heads = {fix.get("original_head_sha")} | {r.get("fix_head") for r in fix.get("rounds") or []
                                              if isinstance(r, dict)}
    heads.discard(None)
    if carried_from not in heads:
        return "carried_from is neither original_head_sha nor a round fix_head"
    return ""


def confirm(task_dir, answer: str, quote: str, source: str, carried_from=None) -> int:
    task_dir = Path(task_dir)
    if not (quote or "").strip():
        print("pr_preflight: confirm refused: empty --quote", file=sys.stderr)
        return 2
    head = str(_intake(task_dir).get("head_sha") or "")
    if not head:
        print("pr_preflight: confirm refused: no head_sha in pr-intake.json", file=sys.stderr)
        return 2
    rec = {
        "schema": pr_run_env.CONFIRM_SCHEMA, "answer": answer, "quote": quote, "source": source,
        "head_sha": head, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if source == "fix-round":
        why = _fix_round_ok(task_dir, answer, quote, carried_from)
        if why:
            print(f"pr_preflight: confirm refused: fix-round: {why}", file=sys.stderr)
            return 2
        rec["carried_from"] = carried_from
    _write_json(task_dir / pr_run_env.CONFIRM_FILE, rec)
    print(f"PR-RUN-CONFIRM answer={answer} head={head[:12]} source={source}")
    return 0


# ---------------------------------------------------------------------------------------------- publish confirm

PUBLISH_FILE = "pr-publish-confirm.json"
PUBLISH_SCHEMA = "laiath.pr-publish-confirm/v1"


def _headless() -> bool:
    return os.environ.get("LAIATH_HEADLESS_GOAL") == "1"


def publish_confirm(task_dir, answer: str, quote: str, source: str) -> int:
    """Records the user's answer to the fix-publish ASK, bound to the PR number and intake head (RTR-6)."""
    import pr_review

    task_dir = Path(task_dir)
    if source == "headless" and not _headless():
        print("publish-confirm refused: headless source without LAIATH_HEADLESS_GOAL=1", file=sys.stderr)
        return 2
    if not (quote or "").strip():
        print("pr_preflight: publish-confirm refused: empty --quote", file=sys.stderr)
        return 2
    c1 = _intake(task_dir)
    number, head = c1.get("number"), str(c1.get("head_sha") or "")
    fix = _read_json(task_dir / "pr-fix.json")
    if isinstance(fix, dict) and fix.get("original_head_sha"):
        head = str(fix["original_head_sha"])
    if not number or not head:
        print("pr_preflight: publish-confirm refused: no number / head_sha in pr-intake.json", file=sys.stderr)
        return 2
    mode = pr_review.publish_mode(c1)
    _write_json(task_dir / PUBLISH_FILE, {
        "schema": PUBLISH_SCHEMA, "answer": answer, "quote": quote, "source": source, "mode": mode,
        "pr_number": number, "head_sha": head, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    print(f"PR-PUBLISH-CONFIRM answer={answer} pr={number} mode={mode} source={source}")
    return 0


def _publish_recorded(task_dir: Path, number) -> bool:
    c = _read_json(task_dir / PUBLISH_FILE)
    return bool(c and c.get("schema") == PUBLISH_SCHEMA and c.get("pr_number") == number)


# ---------------------------------------------------------------------------------------------- model source

def _ask(asks: list, ask_id: str, question: str, record: str) -> None:
    """The one producer of an ASK: (id, question, record command); `<answer>` stands for the user's words."""
    asks.append((ask_id, question, record))


ANSWER = "<answer>"
_MS = "python .laiath/scripts/model_source.py"


def _rec(*parts) -> str:
    """A record command: every part POSIX single-quoted unless it is plain (so `<answer>` renders `'<answer>'`)."""
    return " ".join(shlex.quote(str(p)) for p in parts)


def _model_items(task_dir: Path, rec, asks: list, gaps: list, task_rel: str = "") -> None:
    task_rel = task_rel or task_dir.as_posix()
    ms_cmd = f"python .laiath/scripts/model_source.py intake {task_dir}"
    intake_rec = f"{_MS} intake {_rec(task_rel, ANSWER)}"
    models = (rec or {}).get("models") or []
    failures = (rec or {}).get("failures") or []
    for f in failures:
        status, name, given = f.get("status"), f.get("name", "?"), f.get("given", "?")
        head = str(f.get("detail", "")).split(": ", 1)[0]
        url = head if "://" in head else given
        if f.get("kind") == "http" and status in (404, 401):
            _ask(asks, "model-source", f"model source {given} failed with HTTP {status} ({url}): "
                                       "provide another Hugging Face GGUF repo URL or a local GGUF path",
                 f"{intake_rec} --name {_rec(name)}")
        else:
            gaps.append(("model-source-fetch", f"{name}: {f.get('kind')} failure {status if status else '-'} "
                         f"{_one_line(f.get('detail', ''))}",
                         f"check HTTPS_PROXY / git config http.<endpoint>.proxy / NO_PROXY; {ms_cmd} {given} --name {name}",
                         None))
    if not models and not failures:
        _ask(asks, "model-source", "give the model source: a Hugging Face URL (mirrored automatically) of a GGUF "
                                   "repo, or a local GGUF path", intake_rec)
        return
    by_name = {m.get("name"): m for m in models}
    for code, name, detail in model_source.check(task_dir):
        if code in ("MISSING", "EMPTY"):
            continue
        m = by_name.get(name, {})
        if code == "NEEDS":
            cands = ", ".join(m.get("gguf_local_candidates") or []) or "none found"
            if detail == "gguf-source":
                _ask(asks, f"gguf-source:{name}", f"{name} is not a GGUF repo: give a GGUF path, URL or repo "
                                                  f"(local candidates: {cands})",
                     f"{_MS} intake {_rec(task_rel, m.get('given', '<given>'))} --name {_rec(name)} "
                     f"--gguf {_rec(ANSWER)}")
            else:
                _ask(asks, f"config-source:{name}", f"{name} has no config json: give the config json source "
                                                    f"(local candidates: {cands})",
                     f"{_MS} add-config {_rec(task_rel, name, ANSWER)}")
        else:
            gaps.append((f"model-source-{code.lower()}", f"{name} {_one_line(detail)}",
                         f"{ms_cmd} {m.get('given', '<given>')} --name {name}", None))


def _pr_named_configs(task_dir: Path, intake: dict, rec) -> list:
    try:
        diff = (task_dir / "pr.diff").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    tokens = []
    for ln in diff.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            for t in _JSON_TOKEN.findall(ln[1:]):
                if t not in tokens:
                    tokens.append(t)
    models = (rec or {}).get("models") or []
    recorded = {c.get("name") for m in models for c in (m.get("configs") or [])}
    for c in (rec or {}).get("extra_configs") or []:
        if isinstance(c, dict):
            recorded.add(c.get("name"))
            if c.get("path"):
                recorded.add(str(c["path"]).replace("\\", "/").rsplit("/", 1)[-1])
    tree = {n for m in models for n in (m.get("tree") or [])}
    wt = str(intake.get("worktree") or "")
    shipped = _git_files(wt) if wt else set()
    out = []
    for t in tokens:
        if "/" in t or t in shipped or t in recorded:
            continue
        if t in tree or re.fullmatch(r".*config.*\.json", t, re.I):
            out.append(t)
    return out


def _quant_state(task_dir: Path, rec):
    """-> (wanted quant ids sorted, models, recorded general.file_type values); shared by _quant_gaps and unavailable_quants."""
    keys = []
    try:
        import pr_review_checks
        for c in pr_review_checks._cases(task_dir):
            keys += [k for k in c.get("reach") or [] if isinstance(k, str)]
    except Exception:  # noqa: BLE001  (unreadable testset: no quant keys from it)
        pass
    try:
        items = (json.loads((task_dir / "scope" / "reach.json").read_text(encoding="utf-8")) or {}).get("items")
        keys += [i["key"] for i in items or []
                 if isinstance(i, dict) and i.get("kept") is True and isinstance(i.get("key"), str)]
    except (OSError, ValueError, AttributeError):
        pass
    import pr_impact
    skip = {k.rsplit("quant-", 1)[1] for k in pr_impact.unsupported_quant_keys()}
    wanted = sorted({m.lower() for k in keys for m in _QUANT_RE.findall(k)} - skip)
    models = (rec or {}).get("models") or []
    have = set()
    for m in models:
        p = (m.get("gguf") or {}).get("path")
        if p:
            try:
                ft = gguf_header.read_header(p)["metadata"].get("general.file_type")
            except (OSError, ValueError, KeyError):
                continue
            have.add(ft)
    return wanted, models, have


def _candidate_hits(m: dict, q: str) -> list:
    return [c.get("name", "") for c in (m.get("gguf_candidates") or [])
            if q in c.get("name", "").lower().replace("_", "-")]


def unavailable_quants(task_dir) -> list:
    """Quant ids a reach key wants that no recorded GGUF has and no candidate name matches ([] without a model record)."""
    rec = _read_json(Path(task_dir) / model_source.RECORD)
    if not rec or not rec.get("models"):
        return []
    wanted, models, have = _quant_state(Path(task_dir), rec)
    return sorted(q for q in wanted
                  if QUANT_TYPES[q] not in have and not any(_candidate_hits(m, q) for m in models))


def _quant_gaps(task_dir: Path, rec, gaps: list) -> None:
    wanted, models, have = _quant_state(task_dir, rec)
    for q in wanted:
        if QUANT_TYPES[q] in have:
            continue
        for m in models:
            hits = _candidate_hits(m, q)
            if not hits:
                continue
            cand, name, given = sorted(hits, key=len)[0], m.get("name", "model"), m.get("given", "")
            fix = (f"python .laiath/scripts/model_source.py intake {task_dir} {given} "
                   f"--name {name}-{q} --gguf-file {cand}")
            argv = [sys.executable, str(SCRIPTS_DIR / "model_source.py"), "intake", str(task_dir), given,
                    "--name", f"{name}-{q}", "--gguf-file", cand]
            gaps.append((f"model-quant:{q}", f"no recorded GGUF of file type {QUANT_TYPES[q]}; "
                                             f"candidate {cand} in {name}", fix, argv))
            break


# ---------------------------------------------------------------------------------------------- check

def check(task_dir, phase: str = "r1", task_rel: str = ""):
    """-> (asks, gaps); asks = [(id, question, record command)], gaps = [(id, detail, fix, remedy argv | None)]."""
    task_dir = Path(task_dir)
    task_rel = task_rel or task_dir.as_posix()
    asks: list = []
    gaps: list = []
    intake = _intake(task_dir)
    head = str(intake.get("head_sha") or "")
    wt = str(intake.get("worktree") or "")
    if not intake:
        gaps.append(("intake-missing", "pr-intake.json missing or unreadable",
                     f"python .laiath/scripts/pr_review.py intake {task_dir}", None))
    rec = _read_json(task_dir / model_source.RECORD)
    _model_items(task_dir, rec, asks, gaps, task_rel)
    state = _confirm_state(task_dir, head)
    if state == "declined":
        gaps.append(("run-declined", "the user declined running the PR code",
                     "the user declined; R4 and R5 are skipped and the review is scored static-only (claims unproven: FAIL unless a defect already fails it)", None))
    elif state == "absent":
        _ask(asks, "run-confirm", "confirm running the PR's code on the target box (answer confirm or decline)",
             f"python .laiath/scripts/pr_preflight.py confirm {_rec(task_rel)} --answer confirm|decline "
             f"--quote {_rec(ANSWER)} --source ask")
    import pr_review
    mode = pr_review.publish_mode(intake)
    if mode and not _headless() and not _publish_recorded(task_dir, intake.get("number")):
        num = intake.get("number")
        where = (f"to PR #{num} branch {intake.get('head_ref')}" if mode == "push"
                 else f"as a new PR in {intake.get('base_repo')}")
        _ask(asks, "fix-publish", f"May I push the review fix commits {where} and comment on / close PR #{num}?",
             f"python .laiath/scripts/pr_preflight.py publish-confirm {_rec(task_rel)} "
             f"--answer allow|decline --quote {_rec(ANSWER)} --source ask")
    t = _host_target(task_dir)
    if not t or t.get("exec") in (None, "", "unnamed"):
        _ask(asks, "target-box", "name the target box that builds and runs the PR: local, or an ssh alias "
                                 "(user@host or a ~/.ssh/config Host)",
             f"python .laiath/scripts/pr_preflight.py target {_rec(task_rel)} --answer {_rec(ANSWER)}")
    elif t.get("exec") in ("remote", "wrapper") and not _has_ok_item(task_dir):
        gaps.append(("target-unreachable", f"{t.get('exec')} {t.get('ref')}: no probe item ok",
                     f"check ssh -o BatchMode=yes {t.get('ref')} true, then re-run the target-box record command", None))
    if rec and rec.get("models"):
        for name in _pr_named_configs(task_dir, intake, rec):
            _ask(asks, f"config-source:{name}", f"the PR names {name} and no model records it: give its source "
                                                "(Hugging Face URL or local path)",
                 f"{_MS} add-config {_rec(task_rel, name, ANSWER)}")
    if phase == "r4":
        _r4_items(task_dir, wt, rec, gaps)
    return asks, gaps


def _r4_items(task_dir: Path, wt: str, rec, gaps: list) -> None:
    tools = _tools()
    try:
        envrec = write_env(task_dir, tools)
    except OSError as e:
        envrec = None
        gaps.append(("run-env", f"cannot write {pr_run_env.FILE}: {e}", "fix the task dir permissions", None))
    if envrec is not None and _host_target(task_dir).get("exec") == "remote":
        for key, rel in (("LAIATH_GPU_SYNC", REMOTE_SYNC), ("LAIATH_GPU_PROBE", REMOTE_PROBE)):
            if key not in envrec["env"]:
                gaps.append(("remote-hook", f"exec=remote and no {rel} in the task dir: {pr_run_env.FILE} has no {key}",
                             f"plan/implement write <task>/{rel} (box staging WP), then pr_preflight.py env", None))
    rc, _ = _run([sys.executable, "-I", "-c", "import yaml, jsonschema"], timeout=120)
    if rc != 0:
        gaps.append(("py-deps", "yaml / jsonschema not importable by the harness interpreter",
                     " ".join(PIP_ARGV), PIP_ARGV))
    if wt:
        if tools["cargo"][0] is None:
            gaps.append(("cargo", "cargo not found on PATH or in the toolchain dirs", "install the Rust toolchain", None))
        else:
            env = _env_with_path(os.environ, _prepend_dirs(tools))
            rc, out = _run(["cargo", "fetch", "--locked", "--offline"], cwd=str(Path(wt) / "laiath"), env=env, timeout=600)
            if rc != 0 and LOCKED_MSG in out:
                gaps.append(("cargo-lock-stale", "Cargo.lock does not match the manifests", LOCK_FIX, None))
            elif rc != 0:
                gaps.append(("cargo-fetch", "cargo fetch --locked --offline failed: " + _one_line(out)[-160:],
                             "cargo fetch --locked (cwd <worktree>/laiath)", CARGO_ARGV))
    for n in ("ocloc", "sycl-ls"):
        if tools[n][0] is None:
            gaps.append(("oneapi-tools", f"{n} not found", oneapi_env.ONEAPI_HINT, None))
    _quant_gaps(task_dir, rec, gaps)


def _emit(asks, gaps, phase: str = "r4") -> int:
    """Prints the lines; returns the exit code (0 iff no ASK, and for r4 no GAP)."""
    for i, q, rc_cmd in asks:
        print(f"ASK {i} {_one_line(q)} | record: {rc_cmd}")
    for i, d, fx, _ in gaps:
        print(f"GAP {i} {_one_line(d)} | fix: {_one_line(fx)}")
    rc = 0 if not asks and (phase == "r1" or not gaps) else 1
    print(f"PREFLIGHT ok={1 - rc} asks={len(asks)} gaps={len(gaps)}")
    return rc


def fix(task_dir) -> int:
    task_dir = Path(task_dir)
    _, gaps = check(task_dir, "r4")
    wt = str(_intake(task_dir).get("worktree") or "")
    benv = _env_with_path(child_env.for_task(task_dir, os.environ), _prepend_dirs(_tools()))
    for gid, _d, _f, argv in gaps:
        if argv is None:
            continue
        if gid == "py-deps":
            rc, out = _run(argv, timeout=1800)
        elif gid == "cargo-fetch":
            rc, out = _run(argv, cwd=str(Path(wt) / "laiath"), env=benv, timeout=3600)
        elif gid.startswith("model-quant:"):
            rc, out = _run(argv, timeout=7200)
        else:
            continue
        print(f"FIX {gid} rc={rc}")
        if rc != 0:
            print(_one_line(out)[-300:])
    asks, gaps = check(task_dir, "r4")
    return _emit(asks, gaps)


# ---------------------------------------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pr_preflight.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("task")
    c.add_argument("--for", dest="phase", choices=("r1", "r4"), required=True)
    f = sub.add_parser("fix")
    f.add_argument("task")
    k = sub.add_parser("confirm")
    k.add_argument("task")
    k.add_argument("--answer", choices=("confirm", "decline"), required=True)
    k.add_argument("--quote", required=True)
    k.add_argument("--source", choices=("ask", "start-prompt", "fix-round"), required=True)
    k.add_argument("--carried-from", dest="carried_from", default=None)
    pc = sub.add_parser("publish-confirm")
    pc.add_argument("task")
    pc.add_argument("--answer", choices=("allow", "decline"), required=True)
    pc.add_argument("--quote", required=True)
    pc.add_argument("--source", choices=("ask", "start-prompt", "headless"), required=True)
    e = sub.add_parser("env")
    e.add_argument("task")
    tg = sub.add_parser("target")
    tg.add_argument("task")
    tg.add_argument("--answer", required=True)
    return ap


_WORDS_OPTS = ("--answer", "--quote")


def _join_words(argv: list) -> list:
    """`--answer X` / `--quote X` -> `--answer=X`: the user's words (dash-led or empty) always reach the subcommand."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] in _WORDS_OPTS and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv=None) -> int:
    a = _build_parser().parse_args(_join_words(list(sys.argv[1:] if argv is None else argv)))
    if a.cmd == "check":
        asks, gaps = check(a.task, a.phase, a.task)
        return _emit(asks, gaps, a.phase)
    if a.cmd == "fix":
        return fix(a.task)
    if a.cmd == "confirm":
        return confirm(a.task, a.answer, a.quote, a.source, a.carried_from)
    if a.cmd == "publish-confirm":
        return publish_confirm(a.task, a.answer, a.quote, a.source)
    if a.cmd == "target":
        return target(a.task, a.answer)
    rec = write_env(a.task)
    print(f"PR-RUN-ENV written keys={','.join(rec['env'])} path_prepend={len(rec['path_prepend'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
