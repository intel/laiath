#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Report (and with --remove, delete) a feature worktree made by worktree_create.py.

Reports: dirty tree, commits not on any remote-tracking ref, and non-symlink `.laiath/tasks` content.
`--remove` refuses unless the tree is clean, commits are pushed (or `--allow-unpushed`), and `.laiath/tasks`
is the symlink; it runs `git worktree remove` and keeps the branch.

With `--wp <n>` it handles the sub-worktree `<slug>--wp<n>` (branch `wp/<slug>/<n>`): it reports dirty and
unmerged state (merge into `feat/<slug>`), and `--remove` refuses unless the sub branch is fully merged into the
parent branch; it removes the worktree and deletes the merged `wp/` branch.

Destroy keeps artifacts: before removing, `--remove` SALVAGES the per-worktree state (list: `salvage:` in
`.laiath/worktree.yaml`) into `<primary>/.laiath/tasks/<task>/worktree-archive/<slug>/` with a MANIFEST.json, unlinks the
tasks symlink first (never a recursive delete through it), then runs `git worktree remove`. The branch, the task dirs and the
archive stay. A real (non-symlink) `.laiath/tasks` is refused unless `--merge-tasks` merges it into the primary without
overwriting. `--plan` prints what would be salvaged/kept/deleted and changes nothing.

`--purge` (separate step, worktree already removed) deletes the archive; `--delete-branch` and `--purge-tasks` add the
branch / the task dir and need `--purge`. A purge needs `--approval <d-id>`: a decide.py record that is an escalated
authorization the user answered with approve. Otherwise exit 3 and the `decide.py record --escalate` command to run.

Usage: worktree_finish.py <slug> [--wp N] [--primary PATH] [--remove] [--allow-unpushed] [--task T] [--merge-tasks]
                          [--plan] [--purge --approval D-ID [--delete-branch] [--purge-tasks]]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from worktree_create import default_primary, git

DEFAULT_SALVAGE = (
    ".laiath/.entries",
    ".laiath/.option-pipeline",
    ".laiath/.claim-ledger",
    ".laiath/.sessions",
    ".laiath/.hook-errors.jsonl",
)
MAX_FILE_BYTES = 5 * 1024 * 1024  # telemetry/event files above this are listed in the manifest but not copied
APPROVE_WORDS = ("approve", "allow", "yes")
DECLINE_WORDS = ("cancel", "decline", "skip", "no", "other", "none")


def salvage_list(primary: Path) -> list[str]:
    """`salvage:` list of .laiath/worktree.yaml (tiny parser, no yaml dependency), else the built-in default."""
    cfg = primary / ".laiath" / "worktree.yaml"
    items: list[str] = []
    on = False
    try:
        for ln in cfg.read_text(encoding="utf-8").splitlines():
            if re.match(r"^salvage:\s*$", ln):
                on = True
            elif on and re.match(r"^\s+-\s+\S", ln):
                items.append(ln.split("-", 1)[1].split("#")[0].strip())
            elif on and ln.strip() and not ln.lstrip().startswith("#"):
                on = False
    except OSError:
        pass
    return items or list(DEFAULT_SALVAGE)


def _task_name(path: Path) -> str | None:
    try:
        v = path.read_text(encoding="utf-8").strip().rstrip("/")
    except OSError:
        return None
    return v.replace("\\", "/").split("/")[-1] if v else None


def session_task(wt: Path, sid: str | None = None) -> str | None:
    """Task name of the CALLER's own session pointer in the worktree (`sid` argument, else the env session id).
    Only without any session id: the newest `.sessions/*.task` (printed warning: it may be another session's) or the
    legacy `.current-task`. With a known sid and no pointer of its own: None (pass `--task`)."""
    from common.paths import _safe_sid, session_id
    sid = sid or session_id()
    sdir = wt / ".laiath" / ".sessions"
    if sid:
        return _task_name(sdir / (_safe_sid(sid) + ".task"))
    cands = sorted(sdir.glob("*.task"), key=lambda p: p.stat().st_mtime, reverse=True)
    for c in cands:
        name = _task_name(c)
        if name:
            print(f"WARNING: no session id known; taking the newest pointer {c.name} (may be another session's): pass --task",
                  file=sys.stderr)
            return name
    return _task_name(wt / ".laiath" / ".current-task")


def _tree_stats(p: Path) -> tuple[int, int, list[str]]:
    files = size = 0
    big: list[str] = []
    for f in ([p] if p.is_file() else [x for x in p.rglob("*") if x.is_file() and not x.is_symlink()]):
        n = f.stat().st_size
        if n > MAX_FILE_BYTES:
            big.append(str(f.relative_to(p.parent)))
            continue
        files += 1
        size += n
    return files, size, big


def salvage(primary: Path, wt: Path, slug: str, task: str, merge_tasks: bool, dry: bool) -> dict:
    """Copy per-worktree state and real tasks content into the archive; return the manifest dict."""
    arch = primary / ".laiath" / "tasks" / task / "worktree-archive" / slug
    man: dict = {"slug": slug, "task": task, "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "worktree": str(wt),
                 "items": [], "skipped_big": [], "tasks_merged": [], "tasks_conflicts": []}
    for rel in salvage_list(primary):
        src = wt / rel
        if not (src.exists() or src.is_symlink()) or src.is_symlink():
            continue
        files, size, big = _tree_stats(src)
        man["items"].append({"path": rel, "files": files, "bytes": size})
        man["skipped_big"] += big
        if dry:
            continue
        dst = arch / "state" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True,
                            ignore=lambda d, names: [n for n in names if (Path(d) / n).is_file()
                                                     and not (Path(d) / n).is_symlink()
                                                     and (Path(d) / n).stat().st_size > MAX_FILE_BYTES])
        elif src.stat().st_size <= MAX_FILE_BYTES:
            shutil.copy2(src, dst)
    tasks = wt / ".laiath" / "tasks"
    if merge_tasks and tasks.is_dir() and not tasks.is_symlink():
        ptasks = primary / ".laiath" / "tasks"
        for f in sorted(x for x in tasks.rglob("*") if x.is_file() and not x.is_symlink()):
            rel = f.relative_to(tasks)
            dest = ptasks / rel
            if dest.exists():
                man["tasks_conflicts"].append(str(rel))  # never overwrite: keep the worktree copy in the archive
                if not dry:
                    (arch / "tasks-conflicts" / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, arch / "tasks-conflicts" / rel)
            else:
                man["tasks_merged"].append(str(rel))
                if not dry:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest)
    if not dry:
        arch.mkdir(parents=True, exist_ok=True)
        (arch / "MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    man["archive"] = str(arch)
    return man


def _norm_id(raw: str) -> str:
    d = raw.strip().lower().replace("_", "-")
    return d if d.startswith("d-") else "d-" + d


def _name_in_subject(name: str, subj: str) -> bool:
    """Archive paths (contain a separator) match as a substring; a slug matches on a word boundary (f1 is not in f10)."""
    if "/" in name or os.sep in name:
        return name in subj
    return re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", subj) is not None


def approval_status(primary: Path, d_id: str, wt: Path | None, names: tuple[str, ...] = ()) -> tuple[bool, str]:
    """(ok, why): d_id is an escalated authorization record the user answered with approve (decide.py ledger rows,
    read through the _option_pipeline helpers: effective_ledger keeps the last row per session and id).
    The record subject must start with `May I delete` and, when `names` is given, contain one of them (slug / archive path)."""
    hooks = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "_option_pipeline.py"
    if not hooks.exists():
        hooks = primary / ".claude" / "hooks" / "_option_pipeline.py"
    try:
        spec = importlib.util.spec_from_file_location("_option_pipeline_wtfinish", hooks)
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
    except Exception as e:  # noqa: BLE001
        return False, f"cannot load the decide.py library {hooks}: {e}"
    bases = [primary, wt, Path(os.environ.get("CLAUDE_PROJECT_DIR", "") or primary)]
    try:
        bases.append(Path(git(Path.cwd(), "rev-parse", "--show-toplevel").stdout.strip()))
    except Exception:  # noqa: BLE001
        pass
    seen: set[str] = set()
    found = False
    bad_subject = False
    for b in bases:
        if b is None or str(b) in seen:
            continue
        seen.add(str(b))
        rows = lib.effective_ledger(lib.read_jsonl(lib.ledger_path(lib.pipeline_root(str(b)))))
        for r in rows:
            d = r.get("decision") or {}
            if d.get("id") != d_id:
                continue
            found = True
            if not d.get("escalated_to_user") or d.get("user_only_reason") != "authorization":
                continue
            subj = str(d.get("subject") or "").strip()
            if not subj.lower().startswith("may i delete") or (names and not any(_name_in_subject(n, subj) for n in names)):
                bad_subject = True
                continue
            ans = str(d.get("user_answer") or "").strip().lower()
            if d.get("resolved_by") == "user" and ans.startswith(APPROVE_WORDS) and not any(w in ans.split() for w in DECLINE_WORDS):
                return True, f"{d_id} approved: {ans[:60]}"
    if bad_subject:
        return False, (f"{d_id} subject must start with 'May I delete' and name one of: {', '.join(names) or '(any)'}")
    if found:
        return False, f"{d_id} exists but is not an escalated authorization answered with approve by the user"
    return False, f"no decide.py record {d_id} found"


def record_command(slug: str, d_id: str, what: str) -> str:
    return ("python .laiath/scripts/decide.py record --id " + d_id + " --subject \"May I delete " + what + "?\" "
            "--alt allow:delete-" + slug + ":R0 --chosen allow --tier T0 --reason \"purge is destructive and needs the user's permission\" "
            "--revisit-trigger \"the user answers\" --escalate --user-only-reason authorization "
            "--escalation-evidence \"deleting worktree archives, branches or task dirs needs the user's permission before it runs\" "
            "--no-pipeline-reason \"an approval has no option set to compare\"")


def find_archives(primary: Path, slug: str, task: str | None) -> list[Path]:
    root = primary / ".laiath" / "tasks"
    pat = [root / task / "worktree-archive" / slug] if task else sorted(root.glob(f"*/worktree-archive/{slug}"))
    return [p for p in pat if p.is_dir() and not p.is_symlink()]


def purge(a, primary: Path, slug: str) -> int:
    wt = primary / ".laiath" / "tmp" / "worktrees" / slug
    arch = find_archives(primary, slug, a.task)
    tasks = sorted({p.parents[1].name for p in arch} | ({a.task} if a.task else set()))
    what = [f"archive(s) {', '.join(str(p) for p in arch) or '(none)'}"]
    if a.delete_branch:
        what.append(f"branch feat/{slug}")
    if a.purge_tasks:
        what.append("task dir(s) " + (", ".join(tasks) or "(none)"))
    if a.plan:
        print("PLAN purge would delete: " + "; ".join(what))
        return 0
    if (wt / ".git").exists():
        print(f"REFUSED: worktree {wt} still exists: run --remove first (purge works on the archive afterwards)", file=sys.stderr)
        return 3
    d_id = _norm_id(a.approval) if a.approval else _norm_id(f"purge-{slug}")
    ok, why = approval_status(primary, d_id, None, (slug, *(str(p) for p in arch))) if a.approval else (False, "no --approval given")
    if not ok:
        print(f"REFUSED: purge needs the user's approval ({why}). Record the question, let the user answer it, then re-run "
              f"with --approval {d_id}:\n  " + record_command(slug, d_id, "; ".join(what)), file=sys.stderr)
        return 3
    for p in arch:
        shutil.rmtree(p)
        print(f"deleted archive {p}")
    if a.purge_tasks:
        for t in tasks:
            td = primary / ".laiath" / "tasks" / t
            if td.is_dir() and not td.is_symlink() and td.parent.resolve() == (primary / ".laiath" / "tasks").resolve():
                shutil.rmtree(td)
                print(f"deleted task dir {td}")
    if a.delete_branch:
        r = git(primary, "branch", "-D", f"feat/{slug}", check=False)
        print(f"deleted branch feat/{slug}" if r.returncode == 0 else f"WARNING: branch delete failed: {r.stderr.strip()}")
    return 0


def mark_removed(primary: Path, slug: str, task: str | None) -> None:
    """Add `removed_at` to task.json meta.worktree (kept otherwise); quiet when no matching record."""
    if not task or task == "_unassigned":
        return
    tj = primary / ".laiath" / "tasks" / task / "task.json"
    try:
        data = json.loads(tj.read_text(encoding="utf-8"))
        wtm = (data.get("meta") or {}).get("worktree")
        if not isinstance(wtm, dict) or wtm.get("slug") != slug:
            return
        wtm["removed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tmp = tj.with_name(tj.name + f".{os.getpid()}.tmp")       # temp file in the same dir + os.replace: atomic
        try:
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, tj)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
    except (OSError, ValueError):
        pass


def _foreign_holders(roots: list[Path], task: str) -> list[tuple[str, float]]:
    """(sid, age s) of other sessions whose pointer (in any of `roots`) names `task`."""
    from common.paths import _safe_sid, recent_creator, session_id
    mine = _safe_sid(session_id() or "")
    out: dict[str, float] = {}
    for r in roots:
        for p in sorted((r / ".laiath" / ".sessions").glob("*.task")):
            if p.stem == mine:
                continue
            try:
                got = p.read_text(encoding="utf-8").strip().replace("\\", "/").rstrip("/")
                age = time.time() - p.stat().st_mtime
            except OSError:
                continue
            if got.rsplit("/", 1)[-1] == task:
                out[p.stem] = min(age, out.get(p.stem, age))
    creator = recent_creator(roots[0] / ".laiath" / "tasks" / task)
    if creator and creator[0] != mine and creator[0] not in out:
        out[creator[0]] = creator[1]
    return sorted(out.items())


def _log_cross_session(primary: Path, task: str, holders) -> None:
    import json
    from datetime import datetime, timezone
    from common.paths import session_id
    sid = session_id() or ""
    try:
        with open(primary / ".laiath" / "tasks" / task / "session-log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"sid": sid, "event": "worktree-removed", "released": [s for s, _ in holders],
                                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slug")
    ap.add_argument("--wp", type=int, default=None)
    ap.add_argument("--primary", default=None)
    ap.add_argument("--remove", action="store_true")
    ap.add_argument("--allow-unpushed", action="store_true")
    ap.add_argument("--task", default=None, help="task name owning the archive (default: the worktree's session pointer)")
    ap.add_argument("--cross-session", action="store_true", help="with --remove: destroy the worktree of a task another session holds; only when the user explicitly asked for it")
    ap.add_argument("--merge-tasks", action="store_true", help="allow a real .laiath/tasks dir: merge it into the primary, no overwrite")
    ap.add_argument("--plan", action="store_true", help="dry-run: print what would be salvaged/kept/deleted")
    ap.add_argument("--purge", action="store_true", help="delete the salvage archive (needs --approval)")
    ap.add_argument("--approval", default=None, help="d-id of an answered decide.py authorization record")
    ap.add_argument("--delete-branch", action="store_true", help="with --purge: also delete feat/<slug>")
    ap.add_argument("--purge-tasks", action="store_true", help="with --purge: also delete the task dir")
    a = ap.parse_args(argv)
    if (a.delete_branch or a.purge_tasks or a.approval) and not a.purge:
        print("ERROR: --delete-branch, --purge-tasks and --approval need --purge", file=sys.stderr)
        return 2
    if a.purge and a.wp is not None:
        print("ERROR: --purge does not apply to a sub-worktree", file=sys.stderr)
        return 2

    primary = Path(a.primary).resolve() if a.primary else default_primary()
    if a.purge:
        return purge(a, primary, a.slug)
    wt = primary / ".laiath" / "tmp" / "worktrees" / (a.slug if a.wp is None else f"{a.slug}--wp{a.wp}")
    if not (wt / ".git").exists():
        print(f"ERROR: no worktree at {wt}", file=sys.stderr)
        return 2

    problems: list[str] = []
    if a.remove and a.wp is None:
        root = primary / ".laiath" / "tmp" / "worktrees"
        live = sorted(p.name for p in root.glob(f"{a.slug}--wp*") if (p / ".git").exists())
        for ln in git(primary, "worktree", "list", "--porcelain", check=False).stdout.splitlines():
            if ln.startswith("branch ") and ln.split(None, 1)[1].startswith(f"refs/heads/wp/{a.slug}/"):
                live.append(ln.split(None, 1)[1])
        if live:
            problems.append("live sub-worktrees exist (finish/merge them first): " + ", ".join(sorted(set(live))))
    dirty = git(wt, "status", "--porcelain").stdout.strip()
    if dirty:
        problems.append("dirty tree:\n" + dirty)
    sub_branch = f"wp/{a.slug}/{a.wp}"
    if a.wp is not None:
        # sub branches live only locally: the merge into the parent is the "pushed" condition
        unmerged = git(wt, "log", "--oneline", sub_branch, "--not", f"feat/{a.slug}").stdout.strip()
        if unmerged:
            problems.append(f"{sub_branch} has commits not merged into feat/{a.slug}:\n" + unmerged)
        unpushed = ""
    else:
        unpushed = git(wt, "log", "--oneline", "HEAD", "--not", "--remotes").stdout.strip()
    unpushed_problem = bool(unpushed)
    if unpushed:
        print("unpushed commits (not on any remote-tracking ref):\n" + unpushed)
    tasks = wt / ".laiath" / "tasks"
    if tasks.is_symlink():
        pass
    elif tasks.exists() and not a.merge_tasks:
        problems.append(f"{tasks} is not a symlink (content would be lost; --merge-tasks merges it into the primary): "
                        + (", ".join(sorted(p.name for p in tasks.iterdir())) or "empty dir"))
    for p in problems:
        print("PROBLEM: " + p)
    if not problems and not unpushed_problem:
        print("clean: removable")

    task = a.task or session_task(wt) or "_unassigned"
    holders = _foreign_holders([primary, wt], a.task) if (a.remove and a.task) else []
    if holders and not a.cross_session:
        print("REFUSED: task " + a.task + " is held by another session:\n"
              + "\n".join(f"  session {s} (pointer written {int(g // 60)} min ago)" for s, g in holders)
              + "\nThis task is bound by another conversation. Close/destroy it only if the user explicitly asked you to in this conversation."
              + "\nNEXT: re-run with --cross-session", file=sys.stderr)
        return 3
    if a.plan:
        man = salvage(primary, wt, a.slug, task, a.merge_tasks, dry=True) if a.wp is None else None
        if man is None:
            print(f"PLAN remove sub-worktree {wt}; delete merged branch {sub_branch}")
            return 0
        print(f"PLAN salvage into {man['archive']}: " + (", ".join(f"{i['path']} ({i['files']} files)" for i in man["items"]) or "nothing"))
        if man["skipped_big"]:
            print("PLAN too big to copy (listed only): " + ", ".join(man["skipped_big"]))
        if man["tasks_merged"] or man["tasks_conflicts"]:
            print(f"PLAN merge real tasks content: {len(man['tasks_merged'])} new, {len(man['tasks_conflicts'])} conflicting (kept in archive)")
        print(f"PLAN unlink {tasks} (symlink) then git worktree remove {wt}")
        print(f"PLAN keep: branch feat/{a.slug}, {primary / '.laiath' / 'tasks'}, the archive; delete: nothing (only --purge with approval deletes)")
        return 0
    if not a.remove:
        return 0
    if problems or (unpushed_problem and not a.allow_unpushed):
        print("REFUSED: not removing (fix the problems above, or --allow-unpushed for unpushed commits)", file=sys.stderr)
        return 3
    link_target = None
    venv = wt / ".venv"
    venv_target = None
    if venv.is_symlink():
        venv_target = os.readlink(venv)
        os.unlink(str(venv))  # the link only (no trailing slash, no recursive delete): the primary's venv stays
    def _restore_links() -> None:
        if link_target is not None and not os.path.lexists(str(tasks)):
            os.symlink(link_target, str(tasks))
        if venv_target is not None and not os.path.lexists(str(venv)):
            os.symlink(venv_target, str(venv))

    try:
        if a.wp is None:
            man = salvage(primary, wt, a.slug, task, a.merge_tasks, dry=False)
            print(f"salvaged {len(man['items'])} state item(s) to {man['archive']}")
            if tasks.is_symlink():
                link_target = os.readlink(tasks)
                os.unlink(str(tasks))  # unlink the link itself first: never a recursive delete through it
        r = git(primary, "worktree", "remove", str(wt), check=False)
        if r.returncode != 0 and not git(wt, "status", "--porcelain").stdout.strip():
            # the tree is clean (gated above): only ignored per-worktree state is left and it is salvaged
            r = git(primary, "worktree", "remove", "--force", str(wt), check=False)
    except BaseException:
        _restore_links()   # any exception (salvage included) after the .venv unlink: restore the links, never recurse through them
        raise
    if r.returncode != 0:
        _restore_links()
        print(f"ERROR: git worktree remove failed: {r.stderr.strip()}", file=sys.stderr)
        return 2
    if a.wp is not None:
        d = git(primary, "branch", "-D", sub_branch, check=False)
        if d.returncode != 0:
            print(f"WARNING: could not delete {sub_branch}: {d.stderr.strip()}", file=sys.stderr)
        print(f"removed {wt}; branch {sub_branch} deleted (merged)")
        return 0
    mark_removed(primary, a.slug, a.task or task)
    for s, g in holders:
        print(f"NOTICE: released pointer of session {s} ({int(g // 60)} min ago) while its worktree was destroyed from another session")
    if holders:
        _log_cross_session(primary, a.task, holders)
    print(f"removed {wt}; branch feat/{a.slug} kept")
    return 0


if __name__ == "__main__":
    sys.exit(main())
