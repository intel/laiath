#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generic `task.py` sub-commands: create, the context-file family, the task
lifecycle (start / finish / archive), listing and a few one-field setters.

Every `cmd_*` function takes the parsed argparse namespace and returns a process
exit code. Shared plumbing lives in `task_store`; LAIATH-specific helpers in
`task_laiath`."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import task_base
from dod import dod_ok
import task_laiath
import task_types
from common.git_context import _run_git_command
from common.paths import (
    DIR_ARCHIVE,
    HOLDER_WINDOW_S,
    clear_current_task,
    clear_pointers_to,
    generate_task_date_prefix,
    get_current_task,
    get_repo_root,
    get_tasks_dir,
    recent_creator,
    set_current_task,
)
from common.task_utils import archive_task_complete, find_task_by_name
from task_store import (
    ensure_tasks_dir,
    load_task,
    log_error,
    log_info,
    log_warn,
    resolve_task_dir,
    save_task,
    slugify,
)

_MODES = ("inline", "read")
_PHASES = ("implement", "check", "finish")


# --------------------------------------------------------------------------
# small shared helpers
# --------------------------------------------------------------------------

def _rel(path: Path, root: Path) -> str:
    """Repo-relative form of `path` (posix separators); the raw string when outside."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _git_line(root: Path, *argv: str) -> str:
    rc, out, _ = _run_git_command(list(argv), cwd=root)
    return out.strip() if rc == 0 else ""


def _locate(arg: str, root: Path) -> Path | None:
    """Resolve a task argument and require it to be an existing directory."""
    target = resolve_task_dir(arg, root)
    if target.is_dir():
        return target
    log_error(f"Error: Task directory not found: {arg}")
    return None


def _is_scratch(path: str) -> bool:
    root = get_repo_root().resolve()
    flat = Path(path.replace("\\", "/"))
    target = (flat if flat.is_absolute() else root / flat).resolve()
    return any(target == r or r in target.parents for r in task_laiath.scratch_roots(root))


def _parse_jsonl(path: Path):
    """Yield (line_no, entry-or-None) for each non-blank line; None marks bad JSON."""
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            yield n, json.loads(raw)
        except ValueError:
            yield n, None


def _dump_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# --------------------------------------------------------------------------
# create
# --------------------------------------------------------------------------

def _resolve_assignee(args, root: Path) -> str | None:
    if args.assignee:
        return args.assignee
    from common.paths import get_developer_or_default
    return get_developer_or_default(root)


def _link_parent(args, root: Path, child_name: str, record: dict) -> None:
    """Record the parent/child relationship on both task.json files (basenames only)."""
    parent_dir = resolve_task_dir(args.parent, root)
    parent = load_task(parent_dir)
    if parent is None:
        log_warn(f"Warning: Parent task.json not found: {args.parent}")
        return
    record["parent"] = parent_dir.name
    kids = parent.setdefault("children", [])
    if child_name not in kids:
        kids.append(child_name)
        save_task(parent_dir, parent)
    log_info(f"Linked as child of: {parent_dir.name}")


_PRD_TEMPLATE = (
    "# {title}\n\n"
    "## Request (verbatim)\n\n{request}\n\n"
    "## Goal\n\n\n"
    "## Definition of done\n\n\n"
    "## Not decided\n\n"
)

CLASSIFY_PROMPT = (
    "Classify the request: does it change a rule or policy stated in more than one file?\n"
    "If yes follow docs/harness/design-alignment-playbook.md: add a design-alignment bullet to prd.md.\n"
    "Every general task needs a `## Definition of done` in prd.md before the first plan or implement dispatch."
)

def _dod_missing(prd: Path) -> bool:
    """True when prd.md lacks a `## Definition of done` section with >= 15 non-space chars (missing file counts)."""
    try:
        text = prd.read_text(encoding="utf-8")
    except OSError:
        return True
    return not dod_ok(text)


def _create_precheck(args, who) -> int | None:
    """Exit code for an unusable assignee or --type, else None."""
    if not who:
        log_error("Error: No developer set. Run init_developer.py first or use --assignee")
        return 1
    if args.type and args.type not in task_types.TYPES:
        log_error(f"Error: unknown --type {args.type!r}; choose from: {', '.join(task_types.TYPES)}")
        return 2
    return None


def _meta_for(args) -> dict:
    wanted = (
        ("workflow", args.workflow),
        ("task_type", args.type),
        ("pr", {"ref": args.pr} if args.pr else None),
    )
    return {k: v for k, v in wanted if v}


def _new_task_record(args, root: Path, slug: str, who: str) -> dict:
    from common.paths import session_id
    sid = session_id()
    stamp = datetime.now(timezone.utc)
    snapshot = task_base.capture(root, "create")
    return dict(
        id=slug,
        name=slug,
        title=args.title,
        description=args.description or "",
        status="planning",
        dev_type=None,
        scope=None,
        priority=args.priority,
        creator=who,
        assignee=who,
        createdAt=stamp.astimezone().strftime("%Y-%m-%d"),
        createdTs=stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        completedAt=None,
        branch=None,
        base_branch=snapshot.get("branch") or task_laiath.worktree_base_branch(root),
        base_commit=snapshot,
        worktree_path=None,
        current_phase=0,
        next_action=[dict(phase=n, action=name) for n, name in enumerate(_PHASES, 1)],
        commit=_git_line(root, "rev-parse", "--short", "HEAD"),
        pr_url=None,
        subtasks=[],
        children=[],
        parent=None,
        relatedFiles=[],
        notes="",
        meta={**_meta_for(args), **({"created_by_sid": sid} if sid else {})},
    )


# The cap limits piles of unrelated open tasks created without a parent; the children of a parent (for example
# the stage children `epic.py create` makes) are planned decomposition and are not counted.
OPEN_TASK_CAP = 8
_OPEN = ("planning", "in_progress")
_DATE_PREFIX = re.compile(r"^\d{2}-\d{2}-")


def _close_destroy_text(mine: dict, root: Path, tasks: Path) -> str:
    """Compact close/destroy rules shown with a create refusal, plus this session's open tasks."""
    rows = []
    for n, d in sorted(mine.items()):
        has_wt = bool((d.get("meta") or {}).get("worktree"))
        held = _foreign_holders(root, _rel(tasks / n, root))
        by = f" held by {', '.join(s for s, _ in held)}" if held else ""
        rows.append(f"  {n} status={d.get('status')} worktree={'yes' if has_wt else 'no'} "
                    f"committed={'yes' if _work_committed(root, tasks / n, d) else 'no'}{by}")
    listing = "\n".join(rows) or "  (none)"
    return (
        "Closing a task (rules):\n"
        "- WHO: close and destroy your own session's tasks after the work is committed and task-done-audit passed; "
        "a task bound by another conversation only on the user's explicit request, with --cross-session.\n"
        "- WHEN: the work is done and committed, or abandoned on purpose.\n"
        "- ORDER: task.py finish --complete <dir> -> worktree_finish.py <slug> --remove (keeps artifacts) -> "
        "task.py archive <dir> (refused unless status is completed; --force only to abandon).\n"
        "- PURGE (delete archive, branch or task dirs) is separate and needs a user-approved decide.py "
        "authorization record; agents never purge on their own.\n"
        "Open tasks counted for this session:\n" + listing + "\n"
        "If these are unrelated to this task or not yours to close, pass --force (for this create only)."
    )


def _newest_mtime(folder: Path) -> float:
    newest = 0.0
    for p in [folder, *folder.rglob("*")]:
        newest = max(newest, p.stat().st_mtime)
    return newest


def _work_committed(root: Path, folder: Path, data: dict) -> bool:
    """True when the task's recorded commit differs from HEAD and nothing in its dir is newer than HEAD's commit."""
    try:
        head = _git_line(root, "rev-parse", "--short", "HEAD")
        stamp = _git_line(root, "log", "-1", "--format=%ct")
        if not head or not stamp or data.get("commit") == head:
            return False
        return _newest_mtime(folder) <= float(stamp)
    except (OSError, ValueError):
        return False


def _bound_by_session(root: Path, folder: Path) -> bool:
    """True when this session's pointer names the task or its session-log has a row with this session id."""
    import json as _json
    from common.paths import session_id
    sid = session_id()
    if not sid:
        return False
    pointed = get_current_task(root)
    if pointed and Path(pointed).name == folder.name:
        return True
    try:
        for line in (folder / "session-log.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                if _json.loads(line).get("sid") == sid:
                    return True
            except ValueError:
                continue
    except OSError:
        pass
    return False


def _worktree_hint(folder_name: str, info: dict, file=None) -> None:
    """Print the worktree NEXT line when the task records no worktree."""
    meta = info.get("meta") or {}
    if meta.get("worktree") or meta.get("workflow") == "research" or meta.get("task_type") == "doc":
        return
    slug = _DATE_PREFIX.sub("", folder_name, count=1)
    print(f"NEXT: worktree_create.py {slug} --task {folder_name}  (no worktree yet: required before the first tracked edit)", file=file)


def _lifecycle_refusal(args, root: Path, slug: str) -> str | None:
    """Refusal text for a create that breaks a lifecycle rule (R1-R4), else None."""
    if _DATE_PREFIX.match(slug):
        return (f"Error: slug {slug!r} starts with a date prefix; create adds the date itself. "
                f"Pass --slug {_DATE_PREFIX.sub('', slug, count=1)!r}")
    if getattr(args, "force", False):
        return None
    tasks = get_tasks_dir(root)
    if not args.parent:
        pointed = get_current_task(root)
        current = load_task(root / pointed) if pointed else None
        if current is not None and current.get("status") in _OPEN:
            name = Path(pointed).name
            return (f"Error: current task {name} is still open. "
                    f"NEXT: task.py create ... --parent {name} (same scope) or task.py finish then create (new scope)\n"
                    + _close_destroy_text({name: current}, root, tasks))
    parent_name = resolve_task_dir(args.parent, root).name if args.parent else None
    siblings = {n: d for n, d in _active_tasks(tasks).items()
                if d.get("status") in _OPEN and (d.get("parent") or None) == parent_name}
    # Only siblings this session bound (or children of --parent) can block; others belong to other sessions.
    mine = {n: d for n, d in siblings.items() if parent_name or _bound_by_session(root, tasks / n)}
    done = [n for n, d in mine.items() if _work_committed(root, tasks / n, d)]
    if done:
        return "Error: open sibling tasks with committed work: " + ", ".join(done) + "\n" + _close_destroy_text(mine, root, tasks)
    if not args.parent and len(mine) > OPEN_TASK_CAP:
        oldest = sorted(mine, key=lambda n: mine[n].get("createdTs") or "")[:5]
        return (f"Error: {len(mine)} open tasks at this level (cap {OPEN_TASK_CAP}); oldest: "
                + ", ".join(oldest) + "\n" + _close_destroy_text(mine, root, tasks))
    return None


def cmd_create(args) -> int:
    root = get_repo_root()
    who = _resolve_assignee(args, root)
    failed = _create_precheck(args, who)
    if failed is not None:
        return failed

    base_dir = ensure_tasks_dir(root)
    slug = args.slug or slugify(args.title)
    if not slug:
        log_error("Error: cannot derive a slug from the title; pass --slug")
        return 1
    refusal = _lifecycle_refusal(args, root, slug)
    if refusal:
        log_error(refusal)
        return 2

    folder = base_dir / f"{generate_task_date_prefix()}-{slug}"
    if folder.exists():
        log_warn(f"Warning: Task directory already exists: {folder.name}")
    folder.mkdir(parents=True, exist_ok=True)

    record = _new_task_record(args, root, slug, who)
    if args.parent:
        _link_parent(args, root, folder.name, record)
    if not save_task(folder, record):
        log_error("Error: could not write task.json")
        return 1

    _log_created(folder, record)

    stub = folder / "prd.md"
    if not stub.exists():
        body = _PRD_TEMPLATE.format(title=args.title, request=args.description or "")
        stub.write_text(body, encoding="utf-8")
        log_info(f"Created prd.md stub at {_rel(stub, root)}")

    task_laiath._print_stage_next(folder)
    _worktree_hint(folder.name, record, file=sys.stderr)  # stdout stays exactly the task path
    print(CLASSIFY_PROMPT, file=sys.stderr)
    print(_rel(folder, root))  # last stdout line: callers read the task path from it
    return 0


def _log_created(folder: Path, record: dict) -> None:
    """First session-log row of a new task: the creating session."""
    import json as _json
    import os
    try:
        with open(folder / "session-log.jsonl", "a", encoding="utf-8") as f:
            f.write(_json.dumps({"sid": record["meta"].get("created_by_sid", ""),
                                 "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "cwd": os.getcwd(), "event": "created"}) + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------
# context files
# --------------------------------------------------------------------------

def cmd_init_context(args) -> int:
    """No-op wrapper: the resolver builds the agent doc lists at dispatch; `add-context` pins extra files."""
    print("init-context is a no-op: required reads are resolved at dispatch "
          "(docs/architecture/jit-doc-loading.md); use `task.py add-context` to pin a file.")
    return 0


def cmd_add_context(args) -> int:
    root = get_repo_root()
    task_dir = resolve_task_dir(args.dir, root)
    if not task_dir.is_dir():
        log_error(f"Error: Task directory not found: {args.dir}")
        return 1
    stem = args.file if args.file.endswith(".jsonl") else args.file + ".jsonl"
    path = args.path

    if task_laiath._path_escapes_repo(root, path, args.allow_scratch):
        log_error("Error: Path must be inside the repo (this one is outside the repo): " + path)
        return 1
    target = root / path
    # A sanctioned scratch path may live on another drive or box (`.laiath/tmp/` is in-repo; Windows `/tmp` is drive-relative), so only
    # repo paths must exist here; `validate` applies the same rule.
    if not (args.allow_scratch and _is_scratch(path)) and not target.exists():
        log_error(f"Error: Path not found: {path}")
        return 1

    entry = {"file": path, "reason": args.reason or ""}
    if target.is_dir():
        if not path.endswith("/"):
            entry["file"] = path + "/"
        entry["type"] = "directory"
    if args.mode:
        entry["mode"] = args.mode
    if args.allow_scratch:
        entry["allow_scratch"] = True

    dest = task_dir / stem
    known = []
    if dest.exists():
        known = [e.get("file") for _, e in _parse_jsonl(dest) if isinstance(e, dict)]
    if entry["file"] in known:
        log_warn(f"Warning: already present in {stem}: {entry['file']}")
        return 0
    with dest.open("a", encoding="utf-8") as fh:
        fh.write(_dump_jsonl([entry]))
    print(f"Added {entry['file']} to {stem}")
    return 0


def _problems_for(entry, root: Path) -> list[str]:
    """Diagnostics for one parsed jsonl entry."""
    if not isinstance(entry, dict) or not entry.get("file"):
        return ["missing 'file' field"]
    found = []
    ref = str(entry["file"])
    mode = entry.get("mode")
    if mode is not None and mode not in _MODES:
        found.append(f"Unknown mode: {mode!r}")
    lenient = entry.get("allow_scratch") is True
    if task_laiath._path_escapes_repo(root, ref, lenient):
        found.append(f"Path outside repo: {ref}")
    elif lenient and _is_scratch(ref):
        pass  # sanctioned scratch location, may not exist on every box
    elif entry.get("type") == "directory":
        if not (root / ref).is_dir():
            found.append(f"Directory not found: {ref}")
    elif not (root / ref).exists():
        found.append(f"File not found: {ref}")
    return found


def cmd_validate(args) -> int:
    root = get_repo_root()
    task_dir = _locate(args.dir, root)
    if task_dir is None:
        return 1
    failures = 0
    for name in task_laiath.CONTEXT_JSONL_NAMES:
        src = task_dir / name
        if not src.is_file():
            continue
        for n, entry in _parse_jsonl(src):
            issues = ["invalid JSON"] if entry is None else _problems_for(entry, root)
            for text in issues:
                failures += 1
                print(f"{name}:{n}: {text}")
    if failures:
        print(f"Validation failed: {failures} problem(s)")
        return 1
    print("Validation passed")
    return 0


def cmd_list_context(args) -> int:
    root = get_repo_root()
    task_dir = _locate(args.dir, root)
    if task_dir is None:
        return 1
    for name in task_laiath.CONTEXT_JSONL_NAMES:
        src = task_dir / name
        if not src.is_file():
            continue
        print(f"[{name}]")
        for n, entry in _parse_jsonl(src):
            if isinstance(entry, dict):
                extra = f" (mode={entry['mode']})" if entry.get("mode") else ""
                print(f"  {n}. {entry.get('file', '?')} - {entry.get('reason', '')}{extra}")
            else:
                print(f"  {n}. <invalid JSON>")
    return 0


# --------------------------------------------------------------------------
# lifecycle
# --------------------------------------------------------------------------

_REGISTRY = ".laiath/reference-repos.json"


def _reference_repo_hint(root: Path) -> None:
    print("Reference repos: run `python .laiath/scripts/ref_repos.py status` before design.")
    if not (root / _REGISTRY).is_file():
        print(f"  Note: no registry found at {_REGISTRY}; create it only if a reference repo is needed.")
    print("  An `empty` repos list is valid: record `ref_research: skipped` in that case.")


def cmd_start(args) -> int:
    root = get_repo_root()
    task_dir = _locate(args.dir, root)
    if task_dir is None:
        return 1
    rel = str(Path(_rel(task_dir, root)))
    if not set_current_task(rel, root):
        log_error(f"Error: could not set current task: {rel}")
        return 1
    print(f"Current task: {rel}")
    _reference_repo_hint(root)
    info = load_task(task_dir) or {}
    _worktree_hint(task_dir.name, info)
    if (info.get("meta") or {}).get("workflow") == "research":
        print("Research task: follow /laiath:research-flow. Launch Task Force for the research formation.")
    elif _dod_missing(task_dir / "prd.md"):
        print(CLASSIFY_PROMPT)
    _bind_notes(task_dir, rel, info, root)
    return 0




def _bind_notes(task_dir: Path, rel: str, info: dict, root: Path, resumed_from: str | None = None) -> None:
    """Resume/bind bookkeeping of `task.py start|resume`: session log, other-holder warning, recorded worktree. Never blocks."""
    import json as _json
    import os
    import time
    from common.paths import DIR_SESSIONS, DIR_WORKFLOW, session_id
    sid = session_id()
    try:
        with open(task_dir / "session-log.jsonl", "a", encoding="utf-8") as f:
            row = {"sid": sid or "", "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cwd": os.getcwd()}
            if resumed_from is not None:
                row["resumed_from"] = resumed_from
            f.write(_json.dumps(row) + "\n")
    except OSError:
        pass
    try:
        mine = (sid or "")
        for p in sorted((Path(root) / DIR_WORKFLOW / DIR_SESSIONS).glob("*.task")):
            if p.stem == _safe_sid_name(mine):
                continue
            try:
                same = p.read_text(encoding="utf-8").strip().rstrip("/").replace("\\", "/") == rel.replace("\\", "/").rstrip("/")
                age = time.time() - p.stat().st_mtime
            except OSError:
                continue
            if same and age < HOLDER_WINDOW_S:
                print(f"WARNING: session {p.stem} bound this task {int(age // 60)} min ago; sharing is allowed "
                      "(epic parent+child, review) but concurrent edits may collide.")
    except OSError:
        pass
    wt = (info.get("meta") or {}).get("worktree")
    if isinstance(wt, dict) and wt.get("path"):
        gone = " (removed)" if wt.get("removed_at") else ""
        print(f"Worktree: {wt.get('path')} branch {wt.get('branch')} base {wt.get('base')}{gone}")
        try:
            same_dir = Path(os.getcwd()).resolve() == Path(wt["path"]).resolve()
        except OSError:
            same_dir = False
        if not same_dir and not wt.get("removed_at"):
            print(f"NEXT: cd {wt['path']}  (the task's worktree; start claude there)")


def _pointer_mod(root: Path):
    """The hooks' stdlib `_task_pointer` (one resolution rule for hooks and scripts)."""
    import sys
    hooks = str(Path(__file__).resolve().parents[2] / ".claude" / "hooks")
    if hooks not in sys.path:
        sys.path.insert(0, hooks)
    import _task_pointer
    return _task_pointer


def cmd_current(args) -> int:
    """Print the task dir bound to THIS session (the hooks' resolution: env sid -> own session file; no sid -> legacy)."""
    import sys
    root = get_repo_root()
    ref = get_current_task(root)
    if not ref:
        print("no task bound", file=sys.stderr)
        return 1
    print(ref)
    return 0


def _resume_summary(root: Path) -> None:
    """Open entries and subtasks of the task just bound (the child processes resolve it through the same session pointer)."""
    import subprocess
    import sys
    scripts = Path(__file__).resolve().parent
    for label, argv in (("Subtasks", ["subtasks.py", "summary"]), ("Open entries", ["entries.py", "list", "--open"])):
        try:
            cp = subprocess.run([sys.executable, str(scripts / argv[0])] + argv[1:], cwd=root, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=60)
            out = (cp.stdout or "").strip()
        except (OSError, subprocess.SubprocessError):
            out = ""
        print(f"{label}:\n{out if out else '  (none)'}")


def cmd_resume(args) -> int:
    """`resume` (no arg): ranked candidates, never binds. `resume <task>`: `start` plus the live-holder check.
    `resume --adopt <sid>`: copy a dead prior session's pointer. A live holder is refused without `--takeover`."""
    import os
    import time
    root = get_repo_root()
    tp = _pointer_mod(root)
    from common.paths import _safe_sid, session_id
    mine = session_id()
    adopt = getattr(args, "adopt", None)
    if adopt:
        src = Path(root) / ".laiath" / ".sessions" / (_safe_sid(adopt) + ".task")
        try:
            rel = src.read_text(encoding="utf-8").strip()
            age = time.time() - src.stat().st_mtime
        except OSError:
            log_error(f"Error: no pointer of session {adopt} (nothing to adopt)")
            return 1
        if not rel:
            log_error(f"Error: session {adopt} has an empty pointer")
            return 1
        if _safe_sid(adopt) != _safe_sid_name(mine or "") and age < tp.LIVE_WINDOW_S and not getattr(args, "takeover", False):
            log_error(f"Error: session {adopt} wrote its pointer {int(age // 60)} min ago and looks live; "
                      "refusing to adopt it (--takeover overrides, or bind it with task.py start <task-dir>)")
            return 1
        task_dir = _locate(rel, root)
        if task_dir is None:
            return 1
        return _bind_resume(task_dir, root, tp, mine, resumed_from=adopt)
    if not getattr(args, "dir", None):
        rows = tp.resume_candidates(root, os.getcwd(), mine)
        if not rows:
            print("No resumable tasks (no session-log.jsonl or meta.worktree found). Start one: task.py start <task-dir>")
            return 0
        print("Resume candidates (same cwd/worktree first, then last bound):")
        print(tp.format_candidates(rows))
        print("NEXT: python .laiath/scripts/task.py resume <task>   (never auto-bound; --takeover for a live holder)")
        return 0
    task_dir = _locate(args.dir, root)
    if task_dir is None:
        return 1
    rel = str(Path(_rel(task_dir, root)))
    hsid, hage, hlive = tp.holder_state(root, rel, mine)
    last = tp._last_log(str(task_dir))
    if not hsid and last.get("sid") and last.get("sid") != (mine or ""):
        lat = tp._parse_ts(last.get("at"))
        if lat and time.time() - lat < tp.LIVE_WINDOW_S:
            hsid, hage, hlive = str(last["sid"]), time.time() - lat, True
    if hlive and not getattr(args, "takeover", False):
        log_error(f"Error: session {hsid} holds {rel} (active {int((hage or 0) // 60)} min ago); "
                  "refusing to resume. If that session is gone, re-run with --takeover, or bind it with task.py start <task-dir>.")
        return 1
    return _bind_resume(task_dir, root, tp, mine, resumed_from=hsid or str(last.get("sid") or ""))


def _bind_resume(task_dir: Path, root: Path, tp, mine, resumed_from: str) -> int:
    rel = str(Path(_rel(task_dir, root)))
    if not set_current_task(rel, root):
        log_error(f"Error: could not set current task: {rel}")
        return 1
    print(f"Resumed task: {rel}")
    info = load_task(task_dir) or {}
    _bind_notes(task_dir, rel, info, root, resumed_from=resumed_from or "")
    _resume_summary(root)
    return 0


def _safe_sid_name(sid: str) -> str:
    from common.paths import _safe_sid
    return _safe_sid(sid) if sid else ""


def _foreign_holders(root, rel: str) -> list[tuple[str, float]]:
    """(sid, age seconds) of every other session whose pointer names the task `rel`."""
    import time
    from common.paths import DIR_SESSIONS, DIR_WORKFLOW, session_id
    mine = _safe_sid_name(session_id() or "")
    want = str(rel).replace("\\", "/").rstrip("/")
    out = []
    for p in sorted((Path(root) / DIR_WORKFLOW / DIR_SESSIONS).glob("*.task")):
        if p.stem == mine:
            continue
        try:
            same = p.read_text(encoding="utf-8").strip().replace("\\", "/").rstrip("/") == want
            age = time.time() - p.stat().st_mtime
        except OSError:
            continue
        if same:
            out.append((p.stem, age))
    creator = recent_creator(Path(root) / rel)
    if creator and creator[0] != mine and creator[0] not in {s for s, _ in out}:
        out.append(creator)
    return out


def _cross_session_refusal(holders, flag: bool) -> bool:
    """True (after printing the refusal to stderr) when foreign holders exist and `--cross-session` was not given."""
    if not holders or flag:
        return False
    log_error("Error: this task is held by another session:\n"
              + "\n".join(f"  session {s} (pointer written {int(a // 60)} min ago)" for s, a in holders)
              + "\nThis task is bound by another conversation. Close/destroy it only if the user explicitly asked you to in this conversation."
              + "\nNEXT: re-run with --cross-session")
    return True


def _cross_session_release(task_dir: Path, holders, event: str) -> None:
    """With `--cross-session`: print one NOTICE per released holder and append the session-log row."""
    import json as _json
    from common.paths import session_id
    if not holders:
        return
    for s, a in holders:
        print(f"NOTICE: released pointer of session {s} ({int(a // 60)} min ago) while its task was {event} from another session")
    try:
        with open(task_dir / "session-log.jsonl", "a", encoding="utf-8") as f:
            f.write(_json.dumps({"sid": session_id() or "", "event": event, "released": [s for s, _ in holders],
                                 "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    except OSError:
        pass


def _finish_complete(args, root) -> int:
    """`finish --complete [dir]`: refuse while the task's subtasks ledger has an open item, else mark it completed."""
    import subtasks
    arg = getattr(args, "dir", None) or get_current_task(root)
    if not arg:
        log_error("Error: no current task; pass the task dir")
        return 1
    task_dir = _locate(arg, root)
    if task_dir is None:
        return 1
    holders = _foreign_holders(root, _rel(task_dir, root))
    if _cross_session_refusal(holders, getattr(args, "cross_session", False)):
        return 1
    ledger = task_dir / "subtasks.json"
    open_items = []
    if ledger.is_file():
        items = (subtasks.load_ledger(ledger).get("items") or {})
        open_items = [f"{k} ({v.get('status')})" for k, v in items.items()
                      if v.get("status") not in ("completed", "cancelled")]
    if open_items:
        log_error("Error: open subtasks items: " + ", ".join(open_items)
                  + "\nNEXT: subtasks.py set <id> completed|cancelled --evidence <what>, then re-run finish --complete")
        return 1
    data = load_task(task_dir)
    if data is None:
        log_error(f"Error: cannot read task.json in {arg}")
        return 1
    data["status"] = "completed"
    data["completedAt"] = datetime.now().strftime("%Y-%m-%d")
    save_task(task_dir, data)
    here = get_current_task(root)
    if here and Path(here).name == task_dir.name:
        clear_current_task(root)
    if holders:
        clear_pointers_to(_rel(task_dir, root), root)
        _cross_session_release(task_dir, holders, "completed")
    print(f"Completed task {task_dir.name}\nNEXT: python .laiath/scripts/task.py archive {task_dir.name}")
    return 0


# finish/archive of the active task leaves no session task pointer; the hooks then read the session's prompts against no register.
_NO_ACTIVE_NEXT = ("NEXT: no active task now; python .laiath/scripts/task.py start <task-dir> for the next task "
                   "(python .laiath/scripts/task.py list shows the open ones)")


def cmd_finish(args) -> int:
    root = get_repo_root()
    if getattr(args, "complete", False):
        return _finish_complete(args, root)
    was = get_current_task(root)
    if not was:
        print("No current task set")
        return 0
    held = _finish_hold(root, was)
    if held:
        print(held)
        return 1
    clear_current_task(root)
    print(f"Cleared current task (was: {was})")
    print(_NO_ACTIVE_NEXT)
    return 0


def _finish_hold(root, was) -> str:
    """Hold `finish` once per entries state hash while the task register still holds work. Returns the hold text, or "" to
    proceed (headless runs, no register, nothing holding, any read error, or the same hash already held: that finish writes
    `finish-released` and proceeds). Fail open."""
    import os
    if os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
        return ""
    try:
        import importlib.util
        script = Path(root) / ".laiath" / "scripts" / "entries.py"
        tf = Path(root) / was / "entries.jsonl"
        if not script.is_file() or not tf.is_file():
            return ""
        spec = importlib.util.spec_from_file_location("_entries_finish", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.complete(str(tf))
        if res["ok"]:
            return ""
        h = mod.state_hash(res)
        ids = ["%s %s" % (x["id"], x["prio"]) for x in res["holding"]][:6] + list(res["untriaged"])[:3]
        rows, _notes = mod._read_rows(str(tf))
        if any(r["op"] == "note" and r.get("text") == "finish-held " + h for r in rows):
            mod._append(str(tf), mod._row("note", text="finish-released " + h + " " + ", ".join(ids)))
            return ""
        mod._append(str(tf), mod._row("note", text="finish-held " + h))
        return ("task.py finish: held (RC22) - the task register still holds %d item(s): %s; "
                "running finish again with the register unchanged proceeds.\n"
                "NEXT: start the highest-priority open entry (entries.py list --open), or, for a blocker (class one of %s), "
                "entries.py set <id> blocked --reason \"<class>: <why>\" --evidence <pointer>."
                % (len(ids), ", ".join(ids), ", ".join(mod.BLOCKER_CLASSES)))
    except Exception:
        return ""


def _drop_link(parent_dir: Path, child_name: str) -> None:
    data = load_task(parent_dir)
    if data and child_name in data.get("children", []):
        data["children"] = [c for c in data["children"] if c != child_name]
        save_task(parent_dir, data)


def _archive_commit_refusal(root: Path) -> str | None:
    """Why `task.py archive` must not commit from `root`: tasks reached through the worktree symlink (git cannot add
    beyond a symlink; the artifacts live in the primary), or HEAD on `main` / the configured base branch."""
    if (root / ".laiath" / "tasks").is_symlink():
        return "`.laiath/tasks` is a symlink to the primary checkout's artifacts; archive there is not committed from a worktree"
    cur = task_base._current_branch(root)
    if cur in ("main", "master", task_base._configured_base_branch(root)):
        return f"HEAD is on '{cur}'; the archive commit is never made on the base branch (use a feat/<slug> worktree or --no-commit)"
    return None


def cmd_archive(args) -> int:
    root = get_repo_root()
    tasks = get_tasks_dir(root)
    task_dir = find_task_by_name(args.name, tasks)
    if task_dir is None:
        log_error(f"Error: Task not found: {args.name}")
        cmd_list(_Plain(mine=False, status=None))
        return 1
    holders = _foreign_holders(root, _rel(task_dir, root))
    if _cross_session_refusal(holders, getattr(args, "cross_session", False)):
        return 1
    data = load_task(task_dir) or {}
    if data.get("status") != "completed" and not args.force:
        log_error(f"Error: task status is {data.get('status')!r}, not 'completed' (use --force)")
        return 1

    data["status"] = "completed"
    data["completedAt"] = datetime.now().strftime("%Y-%m-%d")
    if data.get("parent"):
        owner = find_task_by_name(data["parent"], tasks)
        if owner is not None:
            _drop_link(owner, task_dir.name)
    for kid_name in data.get("children", []):
        kid = find_task_by_name(kid_name, tasks)
        kid_data = load_task(kid) if kid else None
        if kid_data is not None:
            kid_data["parent"] = None
            save_task(kid, kid_data)
    save_task(task_dir, data)

    here = get_current_task(root)
    cleared = bool(here and Path(here).name == task_dir.name)
    if cleared:
        clear_current_task(root)
    clear_pointers_to(_rel(task_dir, root), root)
    _cross_session_release(task_dir, holders, "archived")

    moved = archive_task_complete(task_dir, root)
    if not moved:
        return 1
    month = Path(moved["archived_to"]).parent.name
    log_info(f"Archived: {args.name} -> {DIR_ARCHIVE}/{month}/")
    if cleared:
        log_info(_NO_ACTIVE_NEXT)

    refusal = None if args.no_commit else _archive_commit_refusal(root)
    if refusal:
        log_info(f"Not committing the archive: {refusal}")
    elif not args.no_commit:
        _run_git_command(["add", "-A", ".laiath/tasks"], cwd=root)
        rc, _, _ = _run_git_command(["diff", "--cached", "--quiet"], cwd=root)
        if rc != 0:
            _run_git_command(["commit", "-m", f"chore(task): archive {args.name}"], cwd=root)
    print(f".laiath/tasks/{DIR_ARCHIVE}/{month}/{task_dir.name}")
    return 0


def _link_pair(args, attach: bool) -> int:
    root = get_repo_root()
    parent_dir = _locate(args.parent_dir, root)
    child_dir = _locate(args.child_dir, root)
    if parent_dir is None or child_dir is None:
        return 1
    parent, child = load_task(parent_dir), load_task(child_dir)
    if parent is None or child is None:
        log_error("Error: task.json missing on parent or child")
        return 1
    if attach:
        if child.get("parent"):
            log_error(f"Error: {child_dir.name} already has parent {child['parent']}")
            return 1
        parent.setdefault("children", []).append(child_dir.name)
        child["parent"] = parent_dir.name
    else:
        parent["children"] = [c for c in parent.get("children", []) if c != child_dir.name]
        child["parent"] = None
    save_task(parent_dir, parent)
    save_task(child_dir, child)
    verb = "Linked" if attach else "Unlinked"
    print(f"{verb}: {child_dir.name} <-> {parent_dir.name}")
    return 0


def cmd_add_subtask(args) -> int:
    return _link_pair(args, True)


def cmd_remove_subtask(args) -> int:
    return _link_pair(args, False)


def _set_field(args, key: str, value) -> int:
    root = get_repo_root()
    task_dir = _locate(args.dir, root)
    if task_dir is None:
        return 1
    data = load_task(task_dir)
    if data is None:
        log_error(f"Error: no task.json in {args.dir}")
        return 1
    data[key] = value
    save_task(task_dir, data)
    print(f"{key} = {value}")
    return 0


def cmd_set_branch(args) -> int:
    return _set_field(args, "branch", args.branch)


def cmd_set_base_branch(args) -> int:
    return _set_field(args, "base_branch", args.base_branch)


def cmd_set_scope(args) -> int:
    return _set_field(args, "scope", args.scope)


# --------------------------------------------------------------------------
# listing
# --------------------------------------------------------------------------

class _Plain:
    """Minimal namespace stand-in for internal calls."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _active_tasks(tasks: Path) -> dict[str, dict]:
    found = {}
    for d in sorted(tasks.iterdir()) if tasks.is_dir() else []:
        if d.is_dir() and d.name != DIR_ARCHIVE:
            data = load_task(d)
            if data is not None:
                found[d.name] = data
    return found


def cmd_list(args) -> int:
    root = get_repo_root()
    everyone = _active_tasks(get_tasks_dir(root))
    if args.mine:
        from common.paths import get_developer_or_default
        dev = get_developer_or_default(root)
        print(f"My tasks (assignee: {dev}):")
        shown = {k: v for k, v in everyone.items() if v.get("assignee") == dev}
    else:
        print("All active tasks:")
        shown = dict(everyone)
    if args.status:
        shown = {k: v for k, v in shown.items() if v.get("status") == args.status}

    here = get_current_task(root)
    here_name = Path(here).name if here else None

    def emit(name: str, depth: int) -> None:
        data = shown[name]
        kids = [c for c in data.get("children", []) if c in shown]
        line = f"{'  ' * depth}- {name} ({data.get('status', '?')})"
        if kids:
            done = sum(1 for c in kids if shown[c].get("status") == "completed")
            line += f" [{done}/{len(kids)} done]"
        if name == here_name:
            line += " <- current"
        print(line)
        for c in kids:
            emit(c, depth + 1)

    for name, data in shown.items():
        if data.get("parent") not in shown:
            emit(name, 0)
    print(f"Total: {len(shown)} task(s)")
    return 0


def cmd_list_archive(args) -> int:
    root = get_repo_root()
    base = get_tasks_dir(root) / DIR_ARCHIVE
    months = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    if args.month:
        months = [m for m in months if m.name == args.month]
        if not months:
            print(f"No archived tasks for {args.month}")
            return 0
        for entry in sorted(months[0].iterdir()):
            if entry.is_dir():
                print(f"- {entry.name}")
        return 0
    for m in months:
        count = sum(1 for e in m.iterdir() if e.is_dir())
        print(f"{m.name}: {count} task(s)")
    return 0
