#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr_fix.py: the R7 fix round of a pr-review task (plan.md section 10).

Subcommands (WPF2a): open, commit, advance, status. `publish` and `close-original` are WPF2b: it adds them to
COMMANDS. Exit 0 ok, 1 refused (one `REFUSED <code> <detail>` line), 2 usage.

Every subprocess goes through `run_fix` (FIX_ALLOWED_ARGV); `pr-fix.json` is written only here (atomically).
Trusted-root code: a PR fix round never edits it (the grader pin, `pr_review.grader_digest`, refuses a change).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import laiath_resolve  # noqa: E402
import laiath_tmp  # noqa: E402
import pr_preflight  # noqa: E402
import pr_review  # noqa: E402

SCHEMA = "laiath.pr-fix/v1"
FIX_FILE = "pr-fix.json"
POLICY_FILE = Path(".laiath") / "pr-review-policy.json"
DEFAULT_MAX_ROUNDS = 2
INTAKE_FIX_KEYS = ("head_ref", "head_repo", "base_repo", "cross_repository", "maintainer_can_modify")

FIX_ALLOWED_ARGV = {
    "git": {("worktree", "add"), ("add",), ("commit",), ("push",), ("rev-parse",), ("diff",), ("status",),
            ("ls-remote",), ("remote",), ("rev-list",), ("show",), ("reset", "-q")},
    "gh": {("pr", "create"), ("pr", "comment"), ("pr", "close"), ("pr", "view")},
}


class Refused(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail


# ---------------------------------------------------------------------------------------------- subprocess

def check_fix_argv(argv: list[str]) -> None:
    """Raise pr_review.DisallowedArgv unless `argv` is allowed (pure)."""
    D = pr_review.DisallowedArgv
    if not argv or not all(isinstance(a, str) for a in argv):
        raise D(f"bad argv: {argv!r}")
    exe = Path(argv[0]).stem.lower()
    if exe in ("git", "gh"):
        rest = pr_review._git_rest(argv) if exe == "git" else argv[1:]
        if not any(tuple(rest[:len(a)]) == a for a in FIX_ALLOWED_ARGV[exe]):
            raise D(f"{exe} subcommand not allowed: {rest[:2]}")
        if exe == "git" and rest[:1] == ["remote"] and rest != ["remote"] and rest[:2] != ["remote", "get-url"]:
            raise D(f"git remote: only listing and get-url are allowed: {rest[:2]}")
        for a in rest:
            if a == "-f" or a.startswith("--force"):
                raise D(f"{exe}: {a} is refused")
        if exe == "git" and rest[:1] == ["push"] and any(a.startswith("+") or ":+" in a for a in rest[1:]):
            raise D("git push: a +refspec is refused")
        return
    if exe.startswith("python") or exe == Path(sys.executable).stem.lower():
        pr_review.check_argv(argv)  # python children only .laiath/scripts/*
        return
    raise D(f"executable not allowed: {argv[0]}")


def run_fix(argv: list[str], cwd: str | Path | None = None, timeout: float | None = 600) -> subprocess.CompletedProcess:
    check_fix_argv(argv)
    return subprocess.run(argv, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def _git(repo, *args: str) -> tuple[int, str]:
    p = run_fix(["git", "-C", str(repo), *args])
    return p.returncode, (p.stdout.strip() if p.returncode == 0 else (p.stdout + p.stderr).strip())


def _git_raw(repo, *args: str) -> tuple[int, str]:
    p = run_fix(["git", "-C", str(repo), *args])
    return p.returncode, p.stdout


# ---------------------------------------------------------------------------------------------- state file

def _fix_path(task_dir: Path) -> Path:
    return Path(task_dir) / FIX_FILE


def load_fix(task_dir: Path) -> dict | None:
    return pr_review._read_json(_fix_path(task_dir))


def save_fix(task_dir: Path, fix: dict) -> None:
    """Atomic write (tmp + replace): the only writer of pr-fix.json."""
    p = _fix_path(task_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(fix, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _grader_root() -> Path:
    return pr_review.TRUSTED_ROOT


def max_rounds() -> int:
    d = pr_review._read_json(pr_review.TRUSTED_ROOT / POLICY_FILE) or {}
    v = (d.get("fix_round") or {}).get("max_rounds")
    return v if isinstance(v, int) and v >= 1 else DEFAULT_MAX_ROUNDS


def _check_pin(fix: dict) -> None:
    pin = fix.get("grader_pin") or {}
    now = pr_review.grader_digest(_grader_root())
    bad = sorted(p for p in pin if now.get(p) != pin[p])
    if bad:
        raise Refused("grader-changed", ", ".join(bad))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------------------------- items

def _slug(s: str) -> str:
    return re.sub(r"\s+", "_", str(s).strip())


def _loc_path(loc: str) -> str:
    return re.sub(r":\d+(-\d+)?$", "", str(loc or ""))


def fix_items(score: dict) -> list[dict]:
    """Fix items of a FAIL review-score (plan.md 10.1 step 1); harness-touched is never one (RTR-16 shape)."""
    items: list[dict] = []
    seen: set[str] = set()

    def add(id_: str, kind: str, sev: str, ref: str) -> None:
        id_ = _slug(id_)
        if id_ and id_ not in seen:
            seen.add(id_)
            items.append({"id": id_, "kind": kind, "sev": sev, "ref": ref})

    for d in score.get("defects") or []:
        if str(d) != "harness-touched" and not str(d).startswith("open-after-fix:"):  # restates open items
            add("hard:" + str(d), "hard", "HIGH", "")
    for i, f in enumerate(score.get("findings") or []):
        if f.get("sev") in ("MED", "HIGH", "BLOCK"):
            rv = f.get("rv") or f"F{i + 1}"
            add(rv if rv not in seen else f"{rv}#{i + 1}", "finding", f["sev"], _loc_path(f.get("loc", "")))
    for c in score.get("claim_cases") or []:
        if c.get("state") == "fail":
            add("case:" + str(c.get("id")), "case", "HIGH", "")
    for r in score.get("reach") or []:
        if r.get("status") == "REGRESSED":
            add("key:" + str(r.get("key")), "key", "HIGH", "")
    for i, t in enumerate((score.get("ult") or {}).get("new_failures") or []):
        add(f"ult:{i + 1}", "ult", "HIGH", str(t))
    for u in score.get("unproven") or []:
        add("unproven:" + str(u.get("item")), "unproven", "MED", str(u.get("reason") or ""))
    return items


# ---------------------------------------------------------------------------------------------- open

def _default_remote(root: Path) -> str:
    """Remote of the resolved base (`laiath_resolve.base_remote`); `origin` is the documented default."""
    return laiath_resolve.base_remote(root)


def _branch_free(root: Path, name: str, remote: str | None = None) -> bool:
    remote = remote or _default_remote(root)
    rc, _ = _git(root, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}")
    if rc == 0:
        return False
    rc2, out = _git(root, "ls-remote", remote, f"refs/heads/{name}")
    return not (rc2 == 0 and out.strip())  # an ls-remote error counts as free (publish pre-check guards)


def _score_ok(task_dir: Path, intake: dict) -> dict:
    s = pr_review._read_json(task_dir / "review-score.json")
    if (not s or s.get("draft") or s.get("status") != "FAIL" or s.get("head_sha") != intake.get("head_sha")):
        got = "none" if not s else f"status={s.get('status')} draft={bool(s.get('draft'))} head={str(s.get('head_sha'))[:12]}"
        raise Refused("fix-not-failed", f"needs a non-draft FAIL review-score at the intake head: {got}")
    return s


def cmd_open(args) -> int:
    task_dir = Path(args.task).resolve()
    intake = pr_review.load_intake(task_dir)
    if not intake:
        raise Refused("fix-no-intake", "pr-intake.json missing")
    root = pr_review._repo_root(task_dir)
    if root is None:
        raise Refused("fix-no-repo", "task dir is not in a git repo")
    fix = load_fix(task_dir)
    if fix and fix.get("state") in ("done", "exhausted"):
        raise Refused("fix-bound" if fix["state"] == "exhausted" else "fix-done", f"state {fix['state']}")
    if fix:
        _check_pin(fix)
    score = _score_ok(task_dir, intake)
    rounds = list(fix["rounds"]) if fix else []
    if len(rounds) >= max_rounds():
        fix["state"] = "exhausted"
        save_fix(task_dir, fix)
        raise Refused("fix-bound", f"{len(rounds)} rounds, bound {max_rounds()}")
    if rounds and rounds[-1].get("commits") and not rounds[-1].get("fix_head"):
        raise Refused("fix-round-pending", f"round {rounds[-1]['n']} has commits: run advance")
    items = fix_items(score)
    ids = [i["id"] for i in items]

    if not fix:  # round 1: the state file exists before anything can refuse (exhausted needs it)
        fix = {"schema": SCHEMA, "number": intake.get("number"), "original_head_sha": intake["head_sha"],
               "base_ref": intake.get("base_ref"), "base_repo": intake.get("base_repo"),
               "head_ref": intake.get("head_ref"), "head_repo": intake.get("head_repo"),
               "cross_repository": intake.get("cross_repository"),
               "maintainer_can_modify": intake.get("maintainer_can_modify"),
               "mode": pr_review.publish_mode(intake), "fix_branch": "", "remote": intake.get("remote") or _default_remote(root),
               "worktree": "", "grader_pin": pr_review.grader_digest(_grader_root()), "state": "open",
               "rounds": [],
               "publish": {"state": "pending", "attempts": 0, "steps": {}, "range": None, "ref": None,
                           "new_pr_url": None, "comment_url": None, "error": None},
               "close_after_merge": {"original": intake.get("number"), "new_pr": None, "state": "waiting"}}
    if not ids:
        fix["state"] = "exhausted"
        save_fix(task_dir, fix)
        raise Refused("fix-no-progress", "no fix item (harness-touched alone is not one)")
    if rounds and {i["id"] for i in rounds[-1].get("items", [])} == set(ids) and not rounds[-1].get("commits"):
        fix["state"] = "exhausted"
        save_fix(task_dir, fix)
        raise Refused("fix-no-progress", f"round {len(rounds)} had no commit and the items are unchanged")

    if not fix["worktree"]:
        orig = fix["original_head_sha"]
        k = 1
        while True:
            name = f"laiath-review/pr-{fix['number']}-{orig[:8]}-r{k}"
            if _branch_free(root, name, str(intake.get("remote") or _default_remote(root))):
                break
            k += 1
        wt = laiath_tmp.scratch_dir("worktrees") / f"laiath-prfix-{re.sub(r'[^A-Za-z0-9_.-]', '_', task_dir.name)[:40]}-{orig[:8]}"
        if wt.exists():
            wt = wt.with_name(wt.name + f"-r{k}")
        rc, out = _git(root, "worktree", "add", "-b", name, str(wt), orig)
        if rc != 0:
            raise Refused("fix-worktree", out)
        fix["fix_branch"], fix["worktree"] = name, str(wt)

    n = len(rounds) + 1
    snap = task_dir / f"review-score.round-{n}.json"
    snap.write_text((task_dir / "review-score.json").read_text(encoding="utf-8"), encoding="utf-8")
    fix["rounds"] = rounds + [{"n": n, "head_before": intake["head_sha"], "items": items, "commits": [],
                               "fix_head": None, "cannot": []}]
    fix["state"] = "open"
    save_fix(task_dir, fix)
    print(f"PR-FIX-OPEN round={n} items={','.join(ids)} worktree={fix['worktree']} branch={fix['fix_branch']}")
    return 0


# ---------------------------------------------------------------------------------------------- commit

_TEST_FILE_RE = re.compile(r"(^|/)tests/|_test\.rs$|(^|/)test_[^/]*\.py$|_test\.py$")
_MARK_RE = re.compile(r"#\[test\]|#\[tokio::test\]|\bdef test_|\bassert(?:_eq!|_ne!|\b)")
_IGNORE_RE = re.compile(r"#\[ignore\b")


def is_test_file(path: str) -> bool:
    return bool(_TEST_FILE_RE.search(path.replace("\\", "/")))


def marker_count(text: str) -> int:
    return len(_MARK_RE.findall(text)) - len(_IGNORE_RE.findall(text))


def _name_status(entries: str) -> list[tuple[str, list[str]]]:
    out = []
    for line in entries.split("\n"):
        parts = line.rstrip("\r").split("\t")
        if len(parts) >= 2 and parts[0]:
            out.append((parts[0][:1], [p.replace("\\", "/") for p in parts[1:]]))
    return out


def _inside(wt: Path, rel: str) -> bool:
    if not rel or Path(rel).is_absolute() or re.match(r"^[A-Za-z]:", rel):
        return False
    try:
        (wt / rel).resolve().relative_to(wt.resolve())
    except ValueError:
        return False
    return True


def _unstage(wt: Path) -> None:
    run_fix(["git", "-C", str(wt), "reset", "-q"])


def _staged_refusal(wt: Path, ns_text: str, round_items: list[dict]) -> Refused | None:
    _files, grader, kernel = pr_review.classify_files(ns_text)
    if grader:
        return Refused("fix-grader", ", ".join(grader))
    if kernel:
        return Refused("fix-kernel", "kernel source is never fixed in a review round (item stays open)")
    entries = _name_status(ns_text)
    deleted = {p for s, ps in entries for i, p in enumerate(ps) if s == "D" or (s in ("R",) and i == 0)}
    for s, ps in entries:
        if s == "D" and is_test_file(ps[0]) or (s == "R" and is_test_file(ps[0])):
            return Refused("fix-weakens-test", f"{ps[0]} deleted or renamed")
    for s, ps in entries:
        if s == "M" and is_test_file(ps[0]):
            rc1, old = _git_raw(wt, "show", f"HEAD:{ps[0]}")
            rc2, new = _git_raw(wt, "show", f":{ps[0]}")
            if rc1 == 0 and rc2 == 0 and marker_count(new) < marker_count(old):
                return Refused("fix-weakens-test", f"{ps[0]}: test markers {marker_count(old)} -> {marker_count(new)}")
    for it in round_items:
        ref = it.get("ref") or ""
        if ref and ref in deleted:
            return Refused("fix-deletes-cited", f"{ref} (item {it['id']})")
    return None


def _split_ids(s: str) -> list[str]:
    return [x for x in re.split(r"[,\s]+", s or "") if x]


def cmd_commit(args) -> int:
    task_dir = Path(args.task).resolve()
    fix = load_fix(task_dir)
    if not fix or fix.get("state") != "open" or not fix.get("rounds"):
        raise Refused("fix-not-open", "no open fix round (run open)")
    _check_pin(fix)
    rnd = fix["rounds"][-1]
    if rnd.get("fix_head"):
        raise Refused("fix-round-closed", f"round {rnd['n']} already advanced")
    ids = _split_ids(args.items)
    known = {i["id"]: i for i in rnd["items"]}
    unk = [i for i in ids if i not in known]
    if not ids or unk:
        raise Refused("fix-item-unknown", ", ".join(unk) or "--items is empty")
    wt = Path(fix["worktree"])
    if not wt.is_dir():
        raise Refused("fix-worktree", f"{wt} missing")
    files = [f.replace("\\", "/") for f in (args.files or [])]
    for f in files:
        if not _inside(wt, f):
            raise Refused("fix-outside", f)
    rc, out = _git(wt, "add", "--", *files) if files else _git(wt, "add", "-A")
    if rc != 0:
        raise Refused("fix-stage", out)
    _rc, ns_text = _git_raw(wt, "-c", "core.quotePath=false", "diff", "--cached", "--name-status")
    ref = _staged_refusal(wt, ns_text, rnd["items"])
    if ref is None and not ns_text.strip():
        ref = Refused("fix-empty", "nothing staged")
    if ref:
        _unstage(wt)
        raise ref
    trailer = f"Review-Fix-Of: PR #{fix['number']} round {rnd['n']} items {','.join(ids)}"
    cmd = ["commit", "-m", args.message, "-m", trailer]
    rc, out = _git(wt, *cmd)
    if rc != 0 and "tell me who you are" in out.lower():
        rc, out = _git(wt, "-c", "user.name=laiath-review", "-c", "user.email=laiath-review@invalid", *cmd)
    if rc != 0:
        _unstage(wt)
        raise Refused("fix-commit", out)
    rc, sha = _git(wt, "rev-parse", "HEAD")
    if rc != 0:
        raise Refused("fix-commit", sha)
    rnd["commits"].append(sha)
    save_fix(task_dir, fix)
    print(f"PR-FIX-COMMIT round={rnd['n']} sha={sha} items={','.join(ids)}")
    return 0


# ---------------------------------------------------------------------------------------------- advance

def _run_intake(task_dir: Path, head: str, base: str, number: int, remote: str) -> tuple[int, str]:
    script = SCRIPTS_DIR / "pr_review.py"
    argv = [sys.executable, str(script), "intake", str(task_dir), "--offline", "--head", head, "--base", base,
            "--pr", str(number)]
    if remote:
        argv += ["--remote", remote]
    p = run_fix(argv, timeout=900)
    return p.returncode, (p.stdout + p.stderr).strip()


def cmd_advance(args) -> int:
    task_dir = Path(args.task).resolve()
    fix = load_fix(task_dir)
    if not fix or fix.get("state") != "open" or not fix.get("rounds"):
        raise Refused("fix-not-open", "no open fix round (run open)")
    _check_pin(fix)  # first: refuses before intake rewrites anything
    rnd = fix["rounds"][-1]
    if not rnd.get("commits"):
        raise Refused("fix-no-commit", f"round {rnd['n']} has no commit")
    intake = pr_review.load_intake(task_dir) or {}
    head_before, base_tip = str(intake.get("head_sha") or ""), str(intake.get("base_tip_sha") or "")
    wt = Path(fix["worktree"])
    rc, fix_head = _git(wt, "rev-parse", "HEAD")
    if rc != 0 or fix_head != rnd["commits"][-1]:
        raise Refused("fix-head-mismatch", f"worktree HEAD {fix_head} != last commit {rnd['commits'][-1]}")
    confirm = pr_review._read_json(task_dir / "pr-run-confirm.json")
    rc, msg = _run_intake(task_dir, fix_head, base_tip, int(fix["number"]), fix.get("remote") or "")
    if rc != 0:
        raise Refused("fix-intake", msg)
    new = pr_review.load_intake(task_dir) or {}
    for k in INTAKE_FIX_KEYS:
        new[k] = fix.get(k)
    if fix.get("base_ref"):
        new["base_ref"] = fix["base_ref"]  # intake --base took the sha
    pr_review._write_json(task_dir / pr_review.INTAKE_FILE, new)

    scope_p = task_dir / pr_review.SCOPE_FILE
    scope = pr_review._read_json(scope_p)
    if scope is not None:
        snap = scope_p.with_name(f"pr-scope.round-{rnd['n']}.json")
        snap.write_text(scope_p.read_text(encoding="utf-8"), encoding="utf-8")
        scope.setdefault("pr", {})["head_sha"] = fix_head
        pr_review._write_json(scope_p, scope)

    carried = "no"
    if confirm and confirm.get("answer") == "confirm" and confirm.get("head_sha") == head_before:
        crc = pr_preflight.confirm(task_dir, "confirm", confirm.get("quote", ""), "fix-round", carried_from=head_before)
        carried = "yes" if not crc else "refused"
    rnd["fix_head"] = fix_head
    save_fix(task_dir, fix)
    print(f"PR-FIX-ADVANCE round={rnd['n']} head={fix_head} run_confirm_carried={carried}")
    print(f"NEXT pr_impact.py scan {task_dir.as_posix()}")
    return 0


# ---------------------------------------------------------------------------------------------- status

def cmd_status(args) -> int:
    task_dir = Path(args.task).resolve()
    fix = load_fix(task_dir)
    if not fix:
        print("PR-FIX-STATUS state=none")
        return 0
    pub = fix.get("publish") or {}
    print(f"PR-FIX-STATUS state={fix.get('state')} rounds={len(fix.get('rounds') or [])}/{max_rounds()} "
          f"mode={fix.get('mode')} branch={fix.get('fix_branch')} publish={pub.get('state')}")
    for r in fix.get("rounds") or []:
        print(f"round {r['n']}: head_before={str(r.get('head_before'))[:12]} fix_head={str(r.get('fix_head'))[:12]} "
              f"items={','.join(i['id'] for i in r.get('items') or []) or 'none'} "
              f"commits={','.join(c[:12] for c in r.get('commits') or []) or 'none'}")
    return 0


COMMANDS = {"open": cmd_open, "commit": cmd_commit, "advance": cmd_advance, "status": cmd_status}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pr_fix.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("open", "advance", "status"):
        sub.add_parser(name).add_argument("task")
    c = sub.add_parser("commit")
    c.add_argument("task")
    c.add_argument("--items", required=True)
    c.add_argument("--message", required=True)
    c.add_argument("--files", nargs="*", default=None)
    for hook in _extra_parsers:  # WPF2b registers publish / close-original here
        hook(sub)
    args = ap.parse_args(argv)
    try:
        return COMMANDS[args.cmd](args)
    except Refused as r:
        print(f"REFUSED {r.code} {r.detail}".rstrip())
        return 1
    except pr_review.DisallowedArgv as e:
        print(f"REFUSED fix-argv {e}")
        return 1


_extra_parsers: list = []


# ---------------------------------------------------------------------------------------------- publish (WPF2b)

PROTECTED_REFS = ("main", "master", "develop")
PROTECTED_PREFIXES = ("release/", "releases/")


def _protected_ref(ref: str) -> bool:
    return ref in PROTECTED_REFS or ref.startswith(PROTECTED_PREFIXES)


def _url_repo(url: str) -> str:
    """'owner/name' of an https://, git@host: or ssh:// remote url, a plain path ending in o/r(.git), or a bare o/r."""
    m = re.search(r"(?:^|[/:])([^/:]+/[^/:]+?)(?:\.git)?/?$", str(url).strip().replace("\\", "/"))
    return m.group(1).lower() if m else ""


def _gh_json(*args: str) -> tuple[int, object]:
    p = run_fix(["gh", *args])
    if p.returncode != 0:
        return p.returncode, (p.stdout + p.stderr).strip()
    try:
        return 0, json.loads(p.stdout or "null")
    except ValueError:
        return 1, f"bad json from gh: {p.stdout[:200]}"


def _publish_fail(task_dir: Path, fix: dict, step: str, err: str, terminal: bool = False) -> int:
    pub = fix["publish"]
    pub["state"] = "failed"
    pub["attempts"] = int(pub.get("attempts") or 0) + (2 if terminal else 1)
    # plan.md 10.6: the moved-PR error is "pr-moved <state> <oid12>"; every other step is "<step>: <err>"
    pub["error"] = (f"{step} {err}" if step == "pr-moved" else f"{step}: {err}").strip()[:1500]
    save_fix(task_dir, fix)
    print(f"PR-FIX-PUBLISH state=failed step={step} attempts={pub['attempts']} branch={fix.get('fix_branch')}")
    print(pub["error"])
    return 1


def _body(fix: dict, intake: dict) -> str:
    rows = "\n".join(f"- round {r['n']}: {', '.join(i['id'] for i in r.get('items') or []) or 'none'} "
                     f"-> {str(r.get('fix_head') or 'no commit')[:12]}" for r in fix.get("rounds") or [])
    return (f"Review fixes for #{fix['number']} (original head {fix['original_head_sha'][:12]}).\n\n"
            f"Fixed items by round:\n{rows}\n\nREVIEW-VERDICT PASS (post-fix)")


def cmd_publish(args) -> int:
    task_dir = Path(args.task).resolve()
    fix = load_fix(task_dir)
    if not fix or not fix.get("rounds") or not fix["rounds"][-1].get("fix_head"):
        raise Refused("publish-not-ready", "no advanced fix round")
    pub = fix.setdefault("publish", {"state": "pending", "attempts": 0, "steps": {}, "range": None, "ref": None,
                                     "new_pr_url": None, "comment_url": None, "error": None})
    pub.setdefault("steps", {})
    if pub.get("state") in ("pushed", "pr-opened"):
        print(f"PR-FIX-PUBLISH state={pub['state']} (already done)")
        return 0
    if int(pub.get("attempts") or 0) >= 2 or (pub.get("state") == "failed"
                                              and str(pub.get("error") or "").startswith("pr-moved")):
        raise Refused("publish-terminal", f"attempts={pub.get('attempts')} error={pub.get('error')}")
    fix_head = fix["rounds"][-1]["fix_head"]
    s = pr_review._read_json(task_dir / "review-score.json")
    if not s or s.get("draft") or s.get("status") != "PASS" or s.get("head_sha") != fix_head:
        raise Refused("publish-not-passed", "needs a non-draft PASS review-score at the fix head")

    # 1. authorization record (RTR-6)
    c = pr_review._read_json(task_dir / pr_preflight.PUBLISH_FILE)
    if not c or c.get("schema") != pr_preflight.PUBLISH_SCHEMA or c.get("answer") not in ("allow", "decline"):
        raise Refused("publish-unauthorized", "no pr-publish-confirm.json record")
    if c.get("pr_number") != fix.get("number") or c.get("head_sha") != fix.get("original_head_sha"):
        raise Refused("publish-confirm-stale", "record is bound to another PR or head")
    if c.get("source") == "headless" and os.environ.get("LAIATH_HEADLESS_GOAL") != "1":
        raise Refused("publish-unauthorized", "source headless without LAIATH_HEADLESS_GOAL=1")
    if c["answer"] == "decline":
        pub["state"] = "declined"
        save_fix(task_dir, fix)
        print(f"PR-FIX-PUBLISH state=declined branch={fix.get('fix_branch')}")
        return 0
    # 2. grader pin
    _check_pin(fix)
    # 3. remote (RTR-9)
    root = pr_review._repo_root(task_dir)
    wt = Path(fix.get("worktree") or "")
    if root is None or not wt.is_dir():
        raise Refused("fix-worktree", f"{wt} missing")
    base_repo = str(fix.get("base_repo") or "")
    want = _url_repo(base_repo) if base_repo else ""
    remote = None
    rc, names = _git(wt, "remote")
    for name in (names.split() if rc == 0 else []):
        rc2, url = _git(wt, "remote", "get-url", name)
        if rc2 == 0 and want and _url_repo(url) == want:
            remote = name
            break
    if not remote:
        raise Refused("publish-remote-unknown", f"no remote names {base_repo}")
    # 4. target ref (RTR-9, RTR-10)
    mode = fix.get("mode")
    if mode not in ("push", "new-pr"):
        raise Refused("publish-mode-unknown", f"mode {mode}")
    if mode == "push":
        ref = str(fix.get("head_ref") or "")
        if not ref or ref == fix.get("base_ref") or _protected_ref(ref):
            raise Refused("publish-protected-ref", ref)
    else:
        ref = str(fix.get("fix_branch") or "")
        rc, ls = _git(wt, "ls-remote", remote, f"refs/heads/{ref}")
        if rc == 0 and ls.split() and ls.split()[0] != fix_head:
            raise Refused("publish-branch-exists", f"{ref} on {remote} is {ls.split()[0][:12]}")
    # 5. PR state (RTR-9, RTR-12)
    rc, view = _gh_json("pr", "view", str(fix["number"]), "--repo", base_repo, "--json", "state,headRefOid")
    if rc != 0 or not isinstance(view, dict):
        raise Refused("publish-pr-unknown", str(view)[:300])
    already_pushed = False
    if mode == "push" and view.get("state") == "OPEN" and view.get("headRefOid") == fix_head:
        rc_p, ls_p = _git(wt, "ls-remote", remote, f"refs/heads/{ref}")
        already_pushed = rc_p == 0 and bool(ls_p.split()) and ls_p.split()[0] == fix_head
    if not already_pushed and (view.get("state") != "OPEN" or view.get("headRefOid") != fix["original_head_sha"]):
        return _publish_fail(task_dir, fix, "pr-moved",
                             f"{view.get('state')} {str(view.get('headRefOid'))[:12]}", terminal=True)
    # 6. embargo guard (RTR-7)
    merge_base = str((pr_review.load_intake(task_dir) or {}).get("merge_base") or "")
    if not merge_base:
        raise Refused("publish-no-merge-base", "pr-intake.json has no merge_base")
    _rc, names_out = _git_raw(wt, "-c", "core.quotePath=false", "diff", "--name-only", f"{merge_base}..{fix_head}")
    import binary_guard
    bad = binary_guard.find_violations(wt, [x for x in names_out.split("\n") if x.strip()])
    if bad:
        raise Refused("publish-embargo-binary", ", ".join(bad))

    fix["remote"] = remote
    pub["ref"] = ref
    steps = pub["steps"]
    if pub.get("state") == "failed":
        pub["state"] = "retrying"
    # step push
    if "push" not in steps:
        rc, ls = _git(wt, "ls-remote", remote, f"refs/heads/{ref}")
        before = ls.split()[0] if rc == 0 and ls.split() else ""
        if not pub.get("range"):
            frm = before if before and before != fix_head else merge_base
            rc3, revs = _git(wt, "rev-list", f"{frm}..{fix_head}")
            if rc3 != 0:
                frm = merge_base
                rc3, revs = _git(wt, "rev-list", f"{frm}..{fix_head}")
            pub["range"] = {"from": frm, "to": fix_head, "commits": revs.split() if rc3 == 0 else []}
            save_fix(task_dir, fix)
        if before == fix_head:
            steps["push"] = {"sha": fix_head, "skipped": True}
        else:
            rc, out = _git(wt, "push", remote, f"{fix_head}:refs/heads/{ref}")
            if rc != 0:
                return _publish_fail(task_dir, fix, "push", out)
            steps["push"] = {"sha": fix_head, "skipped": False}
        save_fix(task_dir, fix)
    if mode == "push":
        pub["state"], pub["error"] = "pushed", None
        save_fix(task_dir, fix)
        print(f"PR-FIX-PUBLISH state=pushed ref={ref} range={pub['range']['from'][:12]}..{fix_head[:12]} "
              f"commits={len(pub['range']['commits'])}")
        return 0
    # step pr_create
    if "pr_create" not in steps:
        rc, v = _gh_json("pr", "view", ref, "--repo", base_repo, "--json", "url,state")
        if rc == 0 and isinstance(v, dict) and v.get("state") == "OPEN" and v.get("url"):
            url = v["url"]
        else:
            intake = pr_review.load_intake(task_dir) or {}
            title = f"{intake.get('title') or 'PR #' + str(fix['number'])} (review fixes)"
            p = run_fix(["gh", "pr", "create", "--repo", base_repo, "--base", str(fix.get("base_ref")),
                         "--head", ref, "--title", title, "--body", _body(fix, intake)])
            if p.returncode != 0:
                return _publish_fail(task_dir, fix, "pr_create", p.stderr or p.stdout)
            url = (p.stdout.strip().splitlines() or [""])[-1].strip()
        steps["pr_create"] = {"url": url}
        pub["new_pr_url"] = url
        m = re.search(r"/(\d+)/?$", url)
        fix["close_after_merge"]["new_pr"] = int(m.group(1)) if m else None
        save_fix(task_dir, fix)
    # step comment
    if "comment" not in steps:
        newn = fix["close_after_merge"].get("new_pr")
        link = pub.get("new_pr_url") or (f"#{newn}" if newn else "the new PR")
        p = run_fix(["gh", "pr", "comment", str(fix["number"]), "--repo", base_repo, "--body",
                     f"Review fixes are in {link}; this PR is closed once that one is merged."])
        if p.returncode != 0:
            return _publish_fail(task_dir, fix, "comment", p.stderr or p.stdout)
        steps["comment"] = {"url": p.stdout.strip()}
        pub["comment_url"] = p.stdout.strip() or None
        save_fix(task_dir, fix)
    pub["state"], pub["error"] = "pr-opened", None
    fix["close_after_merge"]["state"] = "waiting"
    save_fix(task_dir, fix)
    print(f"PR-FIX-PUBLISH state=pr-opened url={pub.get('new_pr_url')} "
          f"range={pub['range']['from'][:12]}..{fix_head[:12]} commits={len(pub['range']['commits'])}")
    return 0


def cmd_close_original(args) -> int:
    task_dir = Path(args.task).resolve()
    fix = load_fix(task_dir)
    cam = (fix or {}).get("close_after_merge") or {}
    m = cam.get("new_pr")
    if not fix or (fix.get("publish") or {}).get("state") != "pr-opened" or not m:
        raise Refused("close-not-ready", "no opened replacement PR")
    base_repo, n = str(fix["base_repo"]), fix["number"]
    rc, nv = _gh_json("pr", "view", str(m), "--repo", base_repo, "--json", "state")
    if rc != 0 or not isinstance(nv, dict):
        raise Refused("close-pr-unknown", str(nv)[:300])
    if nv.get("state") != "MERGED":
        print(f"WAITING new PR #{m} not merged")
        return 0
    rc, ov = _gh_json("pr", "view", str(n), "--repo", base_repo, "--json", "state,headRefOid")
    if rc != 0 or not isinstance(ov, dict):
        raise Refused("close-pr-unknown", str(ov)[:300])
    orig = fix["original_head_sha"]
    if ov.get("state") != "OPEN":
        cam["state"] = "closed"
    elif ov.get("headRefOid") == orig:
        p = run_fix(["gh", "pr", "close", str(n), "--repo", base_repo, "--comment", f"superseded by #{m}"])
        if p.returncode != 0:
            raise Refused("close-failed", (p.stderr or p.stdout).strip()[:300])
        cam["state"] = "closed"
    else:
        p = run_fix(["gh", "pr", "comment", str(n), "--repo", base_repo, "--body",
                     f"#{m} merged; commits after {orig[:12]} (head now {str(ov.get('headRefOid'))[:12]}) "
                     f"were not reviewed, so this PR is left open."])
        if p.returncode != 0:
            raise Refused("close-failed", (p.stderr or p.stdout).strip()[:300])
        cam["state"] = "moved"
    fix["close_after_merge"] = cam
    save_fix(task_dir, fix)
    print(f"PR-FIX-CLOSE-ORIGINAL state={cam['state']} original=#{n} new=#{m}")
    return 0


def _add_publish_parsers(sub) -> None:
    for name in ("publish", "close-original"):
        sub.add_parser(name).add_argument("task")


COMMANDS["publish"] = cmd_publish
COMMANDS["close-original"] = cmd_close_original
_extra_parsers.append(_add_publish_parsers)


if __name__ == "__main__":
    sys.exit(main())
