#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pr_review.py: intake, intake-check, scope-check, run_allowed. Prints `SUITE pr_review OK` last."""

from __future__ import annotations

import ast
import atexit
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
SCRIPTS = (HERE / "..").resolve()
SCRIPT = SCRIPTS / "pr_review.py"
PY = os.environ.get("PYTHON", sys.executable)
sys.path.insert(0, str(SCRIPTS))

# Worktrees live under `<LAIATH_TMP_ROOT>/worktrees/`; point the root at a test-local dir (inherited by the
# subprocess runs) so no test touches the real `.laiath/tmp/worktrees`.
import laiath_tmp  # noqa: E402

_TMPROOT = laiath_tmp.mkdtemp(prefix="prr-tmproot-")  # under .laiath/tmp/run, computed before the env var is set
os.environ["LAIATH_TMP_ROOT"] = _TMPROOT
atexit.register(shutil.rmtree, _TMPROOT, True)

import pr_review  # noqa: E402

_CLEAN: list = []


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def git(*a: str, cwd: Path) -> str:
    p = subprocess.run(["git", "-c", "protocol.file.allow=always", *a], cwd=cwd,
                       capture_output=True, text=True)
    expect(p.returncode == 0, f"git {a}: {p.stderr}")
    return p.stdout.strip()


def _rm(path: Path) -> None:
    def onerr(fn, p, _e):
        os.chmod(p, 0o700)
        fn(p)
    if path.exists():
        shutil.rmtree(path, onerror=onerr)


def _cleanup() -> None:
    for repo, wts in reversed(_CLEAN):
        for wt in wts:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=repo,
                           capture_output=True, text=True)
            _rm(Path(wt))
        _rm(Path(repo).parent)


def mkrepo(prefix: str) -> tuple[Path, Path, str]:
    """(repo, task_dir, base sha); `main` has one commit, the task dir is gitignored like .laiath/tasks."""
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=_TMPROOT)).resolve()
    repo = root / "repo"
    repo.mkdir()
    git("init", "-q", "-b", "main", cwd=repo)
    for k, v in (("user.email", "t@t"), ("user.name", "t"), ("core.autocrlf", "false"),
                 ("commit.gpgsign", "false")):
        git("config", k, v, cwd=repo)
    (repo / ".laiath").mkdir()
    (repo / ".laiath" / ".gitignore").write_text("tasks/\n", encoding="utf-8")
    (repo / "workloads" / "perf-sweep").mkdir(parents=True)
    (repo / "workloads" / "perf-sweep" / "prompts.json").write_text("{}\n", encoding="utf-8")
    # a per-repo first commit: same-second repos must not share a head sha (and so a `laiath-baseline-<sha8>` worktree)
    (repo / "README.md").write_text(f"base {prefix}\n", encoding="utf-8")
    git("add", "-A", cwd=repo)
    git("commit", "-q", "-m", "base", cwd=repo)
    base = git("rev-parse", "HEAD", cwd=repo)
    task = repo / ".laiath" / "tasks" / "t1"
    task.mkdir(parents=True)
    (task / "task.json").write_text(json.dumps({"id": "t1", "meta": {}}), encoding="utf-8")
    _CLEAN.append((repo, []))
    return repo, task, base


def commit_file(repo: Path, rel: str, text: str, msg: str, amend: bool = False) -> str:
    f = repo / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")
    git("add", "-A", cwd=repo)
    git("commit", "-q", *(["--amend", "--no-edit"] if amend else ["-m", msg]), cwd=repo)
    return git("rev-parse", "HEAD", cwd=repo)


def cli(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, str(SCRIPT), *a], capture_output=True, text=True)


def intake(task: Path, head: str) -> subprocess.CompletedProcess:
    return cli("intake", str(task), "--offline", "--head", head, "--base", "main")


def c1_of(task: Path) -> dict:
    return json.loads((task / "pr-intake.json").read_text(encoding="utf-8"))


def track_wt(repo: Path, task: Path) -> Path:
    wt = Path(c1_of(task)["worktree"])
    for i, (r, wts) in enumerate(_CLEAN):
        if r == repo:
            wts.append(wt)
    return wt


def test_intake_and_dirty() -> None:  # U1
    repo, task, base = mkrepo("prr-u1-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    head = commit_file(repo, "src/new.txt", "pr\n", "pr")
    git("checkout", "-q", "main", cwd=repo)
    p = intake(task, head)
    expect(p.returncode == 0, f"U1 intake rc={p.returncode} {p.stdout} {p.stderr}")
    wt = track_wt(repo, task)
    c1 = c1_of(task)
    expect(c1["head_sha"] == head and c1["merge_base"] == base, f"U1 pins {c1}")
    expect(c1["files"] == ["src/new.txt"] and c1["harness_touched"] is False, f"U1 files {c1}")
    expect(Path(c1["trusted_root"]) == pr_review.TRUSTED_ROOT, "U1 trusted_root")
    expect(git("rev-parse", "HEAD", cwd=wt) == head, "U1 worktree at head")
    expect((task / "pr.diff").read_text(encoding="utf-8").strip() != "", "U1 pr.diff")
    expect((task / "pr-body.md").is_file(), "U1 pr-body.md")
    rec = json.loads((task / "task.json").read_text(encoding="utf-8"))["base_commit"]
    expect(rec["sha"] == base and rec["how"] == "pr-intake", f"U1 base_commit {rec}")
    link = wt / ".laiath" / "tasks" / "t1"
    expect(link.exists() and (link / "task.json").is_file(), "U1 task link")
    p = cli("intake-check", str(task))
    expect(p.returncode == 0, f"U1 intake-check clean rc={p.returncode} {p.stdout}")
    intake_path = task / "pr-intake.json"
    orig_c1 = intake_path.read_text(encoding="utf-8")
    bad_c1 = dict(c1, trusted_root=str(wt))
    intake_path.write_text(json.dumps(bad_c1), encoding="utf-8")
    codes_ = [c for c, _ in pr_review.intake_findings(task)]
    expect("trusted-root-mismatch" in codes_, f"U2 trusted-root-mismatch missing: {codes_}")
    intake_path.write_text(orig_c1, encoding="utf-8")
    expect("trusted-root-mismatch" not in [c for c, _ in pr_review.intake_findings(task)], "U2 real intake clean")
    expect(c1.get("trusted_head_sha") == git("rev-parse", "HEAD", cwd=pr_review.TRUSTED_ROOT),
           f"intake trusted_head_sha {c1.get('trusted_head_sha')!r}")
    old_c1 = {k: v for k, v in c1.items() if k != "trusted_head_sha"}
    intake_path.write_text(json.dumps(old_c1), encoding="utf-8")
    expect([c for c, _ in pr_review.intake_findings(task)] == [], "older intake without trusted_head_sha still passes")
    intake_path.write_text(orig_c1, encoding="utf-8")
    print("intake records trusted_head_sha ok")
    (wt / "src" / "new.txt").write_text("dirty\n", encoding="utf-8")
    p = cli("intake-check", str(task))
    expect(p.returncode == 1 and "worktree-dirty" in p.stdout, f"U1 dirty rc={p.returncode} {p.stdout}")
    print("U1 ok")


def test_offline_with_pr_metadata() -> None:  # --offline + --pr records the PR metadata, keeps head/base
    repo, task, base = mkrepo("prr-offpr-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    head = commit_file(repo, "src/new.txt", "pr\n", "pr")
    git("checkout", "-q", "main", cwd=repo)
    calls: list = []
    info = {"number": 181, "url": "https://example.invalid/o/r/pull/181", "title": "T181",
            "author": {"login": "someone"}, "body": "the PR body\n",
            "headRefOid": "b" * 40, "baseRefOid": "c" * 40, "baseRefName": "other"}
    orig = pr_review._gh_view
    argv = ["intake", str(task), "--pr", "181", "--offline", "--head", head, "--base", "main"]
    try:
        pr_review._gh_view = lambda root, ref, repo_: (calls.append(ref), None)[1]
        rc = pr_review.main(argv)
        expect(rc == 2 and calls == ["181"], f"offline+pr gh failure must fail: rc={rc} calls={calls}")
        expect(not (task / "pr-intake.json").exists() and not (task / "pr-body.md").exists(),
               "offline+pr gh failure wrote intake files")
        pr_review._gh_view = lambda root, ref, repo_: (calls.append(ref), info)[1]
        rc = pr_review.main(argv)
    finally:
        pr_review._gh_view = orig
    expect(rc == 0, f"offline+pr intake rc={rc}")
    wt = track_wt(repo, task)
    c1 = c1_of(task)
    expect((c1["number"], c1["url"], c1["title"], c1["author"]) == (181, info["url"], "T181", "someone"),
           f"offline+pr metadata {c1}")
    expect((task / "pr-body.md").read_text(encoding="utf-8") == info["body"], "offline+pr pr-body.md")
    expect(c1["body_sha256"] == pr_review.hashlib.sha256(info["body"].encode("utf-8")).hexdigest(),
           "offline+pr body_sha256")
    expect(c1["head_sha"] == head and c1["base_ref"] == "main" and c1["base_tip_sha"] == base
           and c1["merge_base"] == base and c1["fetched_ref"] == "", f"offline+pr head/base must stay given: {c1}")
    expect(git("rev-parse", "HEAD", cwd=wt) == head, "offline+pr worktree at given head")
    # plain --offline (no --pr) never calls gh and keeps the empty metadata
    repo2, task2, _b2 = mkrepo("prr-offnopr-")
    git("checkout", "-q", "-b", "pr", cwd=repo2)
    head2 = commit_file(repo2, "src/x.txt", "x\n", "pr")
    git("checkout", "-q", "main", cwd=repo2)
    calls.clear()
    try:
        pr_review._gh_view = lambda root, ref, repo_: (calls.append(ref), info)[1]
        rc = pr_review.main(["intake", str(task2), "--offline", "--head", head2, "--base", "main"])
    finally:
        pr_review._gh_view = orig
    expect(rc == 0 and calls == [], f"plain offline rc={rc} calls={calls}")
    track_wt(repo2, task2)
    c1 = c1_of(task2)
    expect(c1["number"] == 0 and c1["title"] == "" and (task2 / "pr-body.md").read_text(encoding="utf-8") == "",
           f"plain offline metadata {c1}")
    print("offline+pr metadata ok")


def test_harness_runtime() -> None:  # U3 (FIX1): D8 (3) runtime-file skip
    repo, task, base = mkrepo("prr-rt-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    head = commit_file(repo, "src/new.txt", "pr\n", "pr")
    git("checkout", "-q", "main", cwd=repo)
    p = intake(task, head)
    expect(p.returncode == 0, f"rt intake rc={p.returncode} {p.stdout} {p.stderr}")
    wt = track_wt(repo, task)
    live = wt / ".laiath" / ".machine-liveness.json"
    live.write_text("{}\n", encoding="utf-8")
    (wt / ".laiath" / ".machine-liveness.json.target.json").write_text("{}\n", encoding="utf-8")
    codes = [c for c, _ in pr_review.intake_findings(task)]
    expect("worktree-dirty" not in codes and "worktree-laiath-dirty" not in codes,
           f"rt runtime files must be skipped: {codes}")
    sub = wt / ".laiath" / ".machine-liveness.json.d"
    sub.mkdir()
    (sub / "x.py").write_text("x = 1\n", encoding="utf-8")
    codes = [c for c, _ in pr_review.intake_findings(task)]
    expect("worktree-laiath-dirty" in codes or "worktree-dirty" in codes,
           f"rt nested file under a runtime-prefixed dir must be reported: {codes}")
    print("harness-runtime ok")


def test_reintake_and_grader() -> None:  # U4
    repo, task, base = mkrepo("prr-u4-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    h1 = commit_file(repo, "src/new.txt", "pr\n", "pr")
    expect(intake(task, h1).returncode == 0, "U4 first intake")
    track_wt(repo, task)
    expect(c1_of(task)["harness_touched"] is False, "U4 first not harness")
    # force-push: the PR branch is rewritten and now also touches the harness
    commit_file(repo, ".laiath/x.py", "x = 1\n", "x", amend=True)
    h2 = git("rev-parse", "HEAD", cwd=repo)
    expect(h2 != h1, "U4 amend moved head")
    git("checkout", "-q", "main", cwd=repo)
    p = intake(task, h2)
    expect(p.returncode == 0, f"U4 re-intake rc={p.returncode} {p.stdout} {p.stderr}")
    wt = track_wt(repo, task)
    c1 = c1_of(task)
    expect(c1["head_sha"] == h2 and git("rev-parse", "HEAD", cwd=wt) == h2, f"U4 new head {c1}")
    expect(c1["harness_touched"] is True and ".laiath/x.py" in c1["grader_files"], f"U4 grader {c1}")
    expect(cli("intake-check", str(task)).returncode == 0, "U4 intake-check after re-intake")
    # pure classification
    cf = pr_review.classify_files
    expect(cf("M\tworkloads/perf-sweep/prompts.json")[1] == ["workloads/perf-sweep/prompts.json"],
           "U4 existing grader input")
    expect(cf("M\tworkloads/ci-profiles/resolve_ci_profile.py")[1], "U4 resolve_ci_profile")
    expect(cf("A\tworkloads/tests_e2e/new_test.py") == (["workloads/tests_e2e/new_test.py"], [], False),
           "U4 added e2e test is not harness")
    expect(cf("A\tworkloads/perf-sweep/other.json")[1] == [], "U4 added non-input is not harness")
    expect(cf("A\t.github/workflows/x.yml")[1] == [".github/workflows/x.yml"], "U4 .github")
    expect(cf("M\tlaiath/crates/laiath-kernels/sycl/a.cpp")[2] is True, "U4 kernel_touched")
    # FIX14: a quoted path (git quotes `"`, `\` and control chars) fails closed; quotePath=false form is a grader
    expect(cf('A\t".github/workflows/\\303\\274.yml"\n')[1], "U4 quoted grader path -> grader (fail closed)")
    expect(cf('A\t"src/q\\"x.rs"\n')[1], "U4 quoted any path -> grader (fail closed)")
    expect(cf("A\t.github/workflows/ü.yml\n")[1] == [".github/workflows/ü.yml"], "U4 non-ASCII grader path")
    expect(cf("A\tsrc/plain.rs\n") == (["src/plain.rs"], [], False), "U4 ASCII non-grader unchanged")
    # the intake name-status argv carries core.quotePath=false
    seen: list = []
    orig_ra = pr_review.run_allowed

    def spy(argv, *a, **k):
        seen.append(list(argv))
        return orig_ra(argv, *a, **k)

    # intake runs in a subprocess (cli): assert the spy sees the argv _git builds, and the source carries it
    pr_review.run_allowed = spy
    try:
        pr_review._git(repo, "-c", "core.quotePath=false", "diff", "--name-status", f"{base}..{h2}")
    finally:
        pr_review.run_allowed = orig_ra
    expect(any("core.quotePath=false" in a and "--name-status" in a for a in seen), f"U4 quotePath argv {seen}")
    src = (SCRIPTS / "pr_review.py").read_text(encoding="utf-8")
    expect('"-c", "core.quotePath=false", "diff", "--name-status"' in src, "U4 intake source carries quotePath=false")
    expect('"git", "-C", str(repo_root), "-c", "core.quotePath=false",' in src
           and '"diff", "--text", "--no-ext-diff", "--no-textconv", f"{merge_base}..{head}"' in src,
           "FIX16 U3 / FIX18 intake pr.diff argv carries quotePath=false and the text flags")
    # a file written under <wt>/.laiath/tasks/ other than the link fails intake-check
    evil = wt / ".laiath" / "tasks" / "evil.txt"
    evil.write_text("x", encoding="utf-8")
    p = cli("intake-check", str(task))
    expect(p.returncode == 1 and "worktree-laiath-dirty" in p.stdout, f"U4 tamper rc={p.returncode} {p.stdout}")
    evil.unlink()
    expect(cli("intake-check", str(task)).returncode == 0, "U4 intake-check clean again")
    print("U4 ok")


def test_rollback() -> None:  # U5
    repo, task, base = mkrepo("prr-u5-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    head = commit_file(repo, "src/new.txt", "pr\n", "pr")
    git("checkout", "-q", "main", cwd=repo)
    squat = laiath_tmp.scratch_dir("worktrees") / f"laiath-baseline-t1-{head[:8]}"
    expect(not squat.exists(), f"U5 squat path already exists: {squat}")
    try:
        squat.mkdir(parents=True)
        git("init", "-q", cwd=squat)
        for k, v in (("user.email", "t@t"), ("user.name", "t"), ("commit.gpgsign", "false")):
            git("config", k, v, cwd=squat)
        (squat / "o.txt").write_text("other\n", encoding="utf-8")
        git("add", "-A", cwd=squat)
        git("commit", "-q", "-m", "other", cwd=squat)
        before = (task / "task.json").read_bytes()
        p = intake(task, head)
        expect(p.returncode == 2, f"U5 rc={p.returncode} {p.stdout} {p.stderr}")
        expect((task / "task.json").read_bytes() == before, "U5 task.json changed")
        expect(not (task / "pr-intake.json").exists(), "U5 pr-intake.json written")
        expect(not (task / "pr.diff").exists(), "U5 pr.diff written")
    finally:
        _rm(squat)
    print("U5 ok")


def _good_scope() -> dict:
    return {
        "schema": "laiath.pr-scope/v1",
        "pr": {"number": 7, "head_sha": "a" * 40, "merge_base": "b" * 40},
        "claims": [{"id": "CL1", "quote": "adds the AR path", "paths": ["ar"], "models": ["M"],
                    "features": [], "kind": "new"}],
        "paths": {
            "ar": {"claimed": True, "diff_reached": True, "evidence": ["a.rs:10"]},
            "spec_solo": {"claimed": False, "diff_reached": False, "evidence": []},
            "cb_ar": {"claimed": False, "diff_reached": False, "evidence": []},
            "cb_spec": {"claimed": False, "diff_reached": False, "evidence": []},
        },
        "required_paths": ["ar"], "classes": ["FE"], "claimed_models": ["M"],
        "claimed_features": [], "notes": "",
    }


def test_scope_findings() -> None:  # U2
    root = Path(tempfile.mkdtemp(prefix="prr-u2-", dir=_TMPROOT)).resolve()
    _CLEAN.append((root / "x", []))
    task = root / "t"
    (task / "scope").mkdir(parents=True)
    (task / "pr-intake.json").write_text(json.dumps({
        "schema": "laiath.pr-intake/v1", "number": 7, "head_sha": "a" * 40, "merge_base": "b" * 40}),
        encoding="utf-8")
    (task / "pr-body.md").write_text("This PR adds the AR path for M.\n", encoding="utf-8")
    sc = task / "scope" / "pr-scope.json"
    impact = task / "impact.json"

    def codes(d: dict | None, imp: dict | None = None) -> set[str]:
        if d is None:
            sc.unlink(missing_ok=True)
        else:
            sc.write_text(json.dumps(d), encoding="utf-8")
        impact.unlink(missing_ok=True)
        if imp is not None:
            impact.write_text(json.dumps(imp), encoding="utf-8")
        return {c for c, _ in pr_review.scope_findings(task)}

    good = _good_scope()
    good["claims"][0]["quote"] = "adds the AR path"
    expect(codes(good) == set(), f"U2 good scope has findings: {pr_review.scope_findings(task)}")
    expect(codes(good, {"items": [{"key": "M:ar"}]}) == set(), "U2 good scope with impact")

    def mut(fn):
        d = copy.deepcopy(good)
        fn(d)
        return d

    table = [
        ("scope-missing", None, None),
        ("claim-quote-missing", mut(lambda d: d["claims"][0].update(quote="not in the body")), None),
        ("part-unknown", mut(lambda d: d["paths"].pop("cb_ar")), None),
        ("part-unknown", mut(lambda d: d["paths"].update(zz={"claimed": False, "diff_reached": False})), None),
        ("part-unknown", mut(lambda d: d["required_paths"].append("zz")), None),
        ("required-paths-mismatch", mut(lambda d: d.update(required_paths=[])), None),
        ("pr-pin-mismatch", mut(lambda d: d["pr"].update(head_sha="c" * 40)), None),
        ("pr-pin-mismatch", mut(lambda d: d["pr"].update(merge_base="c" * 40)), None),
        ("evidence-missing", mut(lambda d: d["paths"]["ar"].update(evidence=[])), None),
        ("claim-unreached", mut(lambda d: d["paths"]["ar"].update(diff_reached=False, evidence=[])), None),
        ("claim-unreached", good, {"items": [{"key": "Other:ar"}]}),
        ("schema-invalid", mut(lambda d: d["claims"][0].update(kind="bogus")), None),
        ("schema-invalid", mut(lambda d: d.update(schema="laiath.scope/v2")), None),
    ]
    for code, d, imp in table:
        got = codes(d, imp)
        expect(code in got, f"U2 expected {code}, got {got}")
    print("U2 ok")


_SCAN = ("pr_review.py", "pr_review_checks.py", "pr_impact.py", "pr_rv_scan.py", "review_score.py")
_DRIVER_EXEMPT = {"regress_parity.py": "validation driver run by validation_status.py; "
                  "guard = _test_regress_parity.py U4 (plan.md D7 (b))"}


def _subprocess_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """(line, name) of every subprocess/os process call not inside a function named run_allowed."""
    bad: list[tuple[int, str]] = []
    from_sub: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "subprocess":
            from_sub |= {a.asname or a.name for a in n.names}
    os_bad = ("system", "popen", "execv", "execl", "spawn", "startfile")

    def visit(node: ast.AST, inside: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run_allowed":
            inside = True
        if isinstance(node, ast.Call) and not inside:
            f = node.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                if f.value.id == "subprocess" or (f.value.id == "os" and f.attr.startswith(os_bad)):
                    bad.append((node.lineno, f"{f.value.id}.{f.attr}"))
            elif isinstance(f, ast.Name) and f.id in from_sub:
                bad.append((node.lineno, f.id))
        for c in ast.iter_child_nodes(node):
            visit(c, inside)

    visit(tree, False)
    return bad


def test_run_allowed_only() -> None:  # U3
    expect(set(_SCAN) | set(_DRIVER_EXEMPT) == {"pr_review.py", "pr_review_checks.py", "pr_impact.py",
                                                "pr_rv_scan.py", "review_score.py", "regress_parity.py"},
           "U3 scan set is not the six new scripts")
    expect(not (set(_SCAN) & set(_DRIVER_EXEMPT)), "U3 _SCAN and _DRIVER_EXEMPT overlap")
    seen = 0
    for name in _SCAN:
        f = SCRIPTS / name
        if not f.is_file():
            continue
        seen += 1
        bad = _subprocess_calls(ast.parse(f.read_text(encoding="utf-8")))
        expect(not bad, f"U3 {name}: subprocess call outside run_allowed: {bad}")
    expect(seen >= 1, "U3 scanned nothing")
    # positive control: the scanner flags a call outside run_allowed and ignores one inside it
    ctl = ast.parse("import subprocess\ndef f():\n    subprocess.run(['x'])\n"
                    "def run_allowed():\n    subprocess.run(['y'])\n")
    expect(_subprocess_calls(ctl) == [(3, "subprocess.run")], "U3 scanner control")
    for argv in (["gh", "pr", "comment", "1"], ["gh", "pr", "review", "1"], ["gh", "pr", "merge", "1"],
                 ["gh", "issue", "comment", "1"], ["gh", "api", "repos/x/y"], ["gh", "pr", "edit", "1"],
                 ["git", "push"], ["git", "-C", "x", "push", "origin"], ["git", "-c", "a=b", "push"],
                 ["git", "commit", "-m", "x"], ["git", "worktree", "remove", "x"], ["curl", "http://x"],
                 ["python", str(Path(tempfile.gettempdir()) / "evil.py")], []):
        try:
            pr_review.run_allowed(argv)
        except pr_review.DisallowedArgv:
            continue
        expect(False, f"U3 run_allowed accepted {argv}")
    scripts = pr_review.TRUSTED_ROOT / ".laiath" / "scripts"
    for argv in (["gh", "pr", "view", "1", "--json", "number"], ["git", "-C", "x", "fetch", "origin"],
                 ["git", "ls-remote", "origin"], ["git", "-c", "a=b", "merge-base", "a", "b"],
                 ["git", "worktree", "add", "x"], ["git", "worktree", "list"], ["git", "diff"],
                 ["git", "status"], ["git", "show", "x"], ["git", "log"], ["git", "rev-parse", "HEAD"],
                 ["cargo", "metadata", "--no-deps"], ["rg", "-w", "x"],
                 [sys.executable, str(scripts / "baseline_worktree.py"), "t"]):
        pr_review.check_argv(argv)
    print("run-allowed-only ok")


def test_fix18_nul_byte_diff() -> None:  # FIX18 U1
    repo, _task, base = mkrepo("prr-f18-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    d = repo / "src"
    d.mkdir()
    (d / "q.rs").write_bytes(b'fn main(){ let m = "qwen35"; } // \x00\n')
    git("add", "-A", cwd=repo)
    git("commit", "-q", "-m", "nul", cwd=repo)
    head = git("rev-parse", "HEAD", cwd=repo)
    src = (SCRIPTS / "pr_review.py").read_text(encoding="utf-8")
    # the real argv is the source's pr.diff call: it must carry every flag used below
    flags = ["-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904", "diff", "--text", "--no-ext-diff",
             "--no-textconv"]
    expect('"attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904"' in src
           and all(f'"{f}"' in src for f in flags[2:]), "FIX18 U1 intake source carries the text flag set")
    cmd_new = ["git", "-C", str(repo), "-c", "core.quotePath=false", *flags, f"{base}..{head}"]
    out = subprocess.run(cmd_new, capture_output=True).stdout.decode("utf-8", "replace")
    expect("+fn main" in out and "Binary files" not in out, f"FIX18 U1 text hunk shown: {out!r}")
    # NEGATIVE CONTROL: the pre-FIX18 argv (no --text) prints Binary files for the same repo
    old = ["git", "-C", str(repo), "-c", "core.quotePath=false", "diff", f"{base}..{head}"]
    out_old = subprocess.run(old, capture_output=True).stdout.decode("utf-8", "replace")
    expect("Binary files" in out_old, f"FIX18 U1 negative control: pre-FIX18 argv hides the file: {out_old!r}")
    print("FIX18 U1 ok")


def test_fix19() -> None:  # FIX19 U2 (classify_files keeps the whole path) + U4 (status attribute-neutral)
    cf = pr_review.classify_files
    for sep in ("\x0c", "\x0b", "\x1c", "\x85", " ", "\r"):
        p = f"docs/a{sep}b.rs"
        expect(cf(f"A\t{p}\n")[0] == [p], f"FIX19 U2 classify_files truncated a path holding {sep!r}")
    expect(cf("A\tsrc/a b.rs\r\n\nM\tsrc/c.rs\n")[0] == ["src/a b.rs", "src/c.rs"], "FIX19 U2 CRLF / empty lines")
    # raw=True returns bytes untranslated (a bare CR survives)
    p = pr_review.run_allowed([sys.executable, str(SCRIPTS / "pr_review.py"), "--help"], raw=True)
    expect(isinstance(p.stdout, bytes), "FIX19 run_allowed raw=True returns bytes")
    # U4: the intake_findings dirty-check status argv carries the attribute-neutral -c options
    repo, task, _base = mkrepo("prr-f19-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    head = commit_file(repo, "src/new.txt", "pr\n", "pr")
    git("checkout", "-q", "main", cwd=repo)
    expect(intake(task, head).returncode == 0, "FIX19 U4 intake")
    track_wt(repo, task)
    seen: list = []
    orig = pr_review.run_allowed

    def spy(argv, *a, **k):
        seen.append(list(argv))
        return orig(argv, *a, **k)

    pr_review.run_allowed = spy
    try:
        pr_review.intake_findings(task)
    finally:
        pr_review.run_allowed = orig
    st = [a for a in seen if "status" in a and "--ignored" not in a]
    expect(st and all("attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904" in a and "core.autocrlf=false" in a
                      for a in st), f"FIX19 U4 status argv not attribute-neutral: {st}")
    print("FIX19 ok")


class _P:
    def __init__(self, rc: int, out: str = "", err: str = "") -> None:
        self.returncode, self.stdout, self.stderr = rc, out, err


def test_fork_fields_and_grader_digest() -> None:  # WPF1 U1
    url = "https://github.com/org/repo/pull/7"
    same = {"headRefName": "feat", "headRepository": {"name": "repo"}, "headRepositoryOwner": {"login": "org"},
            "isCrossRepository": False, "maintainerCanModify": True}
    fork = dict(same, headRepositoryOwner={"login": "contrib"}, isCrossRepository=True, maintainerCanModify=False)
    k = pr_review._fork_keys(same, url)
    expect(k == {"head_ref": "feat", "head_repo": "org/repo", "base_repo": "org/repo", "cross_repository": False,
                 "maintainer_can_modify": True}, f"same-repo keys {k}")
    expect(pr_review.publish_mode(k) == "push", "same repo -> push")
    k = pr_review._fork_keys(fork, url)
    expect(k["head_repo"] == "contrib/repo" and k["cross_repository"] is True, f"fork keys {k}")
    expect(pr_review.publish_mode(k) == "new-pr", "fork -> new-pr")
    expect(pr_review.publish_mode(dict(k, maintainer_can_modify=True)) == "new-pr", "maintainer flag never changes mode")
    gone = pr_review._fork_keys(dict(fork, headRepository=None), url)
    expect(gone["head_repo"] is None and gone["cross_repository"] is True, f"deleted fork {gone}")
    nul = pr_review._fork_keys(None, "")
    expect(set(nul.values()) == {None} and len(nul) == 5, f"null keys {nul}")
    expect(pr_review.publish_mode(nul) is None and pr_review.publish_mode({}) is None, "unknown mode None")
    ghe = pr_review._repo_from_url("https://ghe.example.com/o/r/pull/3")
    expect(ghe == "ghe.example.com/o/r", f"GHE base_repo {ghe}")
    expect(pr_review._repo_from_url("https://github.com/o/r/pull/3") == "o/r", "github.com base_repo")
    # _gh_view: gh rejects a fork field -> one retry without the five fields
    seen: list = []
    orig = pr_review.run_allowed

    def fake_ok(argv, **kw):
        f = argv[argv.index("--json") + 1]
        seen.append(f)
        if "headRefName" in f:
            return _P(1, "", "Unknown JSON field: \"isCrossRepository\"")
        return _P(0, json.dumps({"number": 7}))
    try:
        pr_review.run_allowed = fake_ok
        info = pr_review._gh_view(Path("."), "7", None)
    finally:
        pr_review.run_allowed = orig
    expect(info == {"number": 7} and len(seen) == 2 and "headRefName" not in seen[1], f"gh retry {seen}")
    expect(set(pr_review._fork_keys(info, url).values()) - {"org/repo"} == {None}, "retry keys null")
    # an unrelated gh error is not retried
    seen.clear()
    try:
        pr_review.run_allowed = lambda argv, **kw: (seen.append(1), _P(1, "", "HTTP 404"))[1]
        info = pr_review._gh_view(Path("."), "7", None)
    finally:
        pr_review.run_allowed = orig
    expect(info is None and len(seen) == 1, f"no retry on other error {seen}")
    # intake integration: offline + --pr with a fork view, then offline without --pr
    repo, task, base = mkrepo("prr-fork-")
    git("checkout", "-q", "-b", "pr", cwd=repo)
    head = commit_file(repo, "src/new.txt", "pr\n", "pr")
    git("checkout", "-q", "main", cwd=repo)
    view = {"number": 7, "url": url, "title": "T", "author": {"login": "a"}, "body": "b", **fork}
    orig_view = pr_review._gh_view
    try:
        pr_review._gh_view = lambda root, ref, repo_: view
        rc = pr_review.main(["intake", str(task), "--pr", "7", "--offline", "--head", head, "--base", "main"])
    finally:
        pr_review._gh_view = orig_view
    expect(rc == 0, f"fork intake rc={rc}")
    track_wt(repo, task)
    c1 = c1_of(task)
    expect((c1["head_ref"], c1["head_repo"], c1["base_repo"], c1["cross_repository"],
            c1["maintainer_can_modify"]) == ("feat", "contrib/repo", "org/repo", True, False), f"intake keys {c1}")
    expect(pr_review.intake_findings(task) == [], "intake still valid with keys")
    repo2, task2, _b = mkrepo("prr-forknull-")
    git("checkout", "-q", "-b", "pr", cwd=repo2)
    head2 = commit_file(repo2, "src/x.txt", "x\n", "pr")
    git("checkout", "-q", "main", cwd=repo2)
    expect(intake(task2, head2).returncode == 0, "offline intake")
    track_wt(repo2, task2)
    c2 = c1_of(task2)
    expect(all(c2[x] is None for x in ("head_ref", "head_repo", "base_repo", "cross_repository",
                                       "maintainer_can_modify")), f"offline nulls {c2}")
    # grader_digest
    d = Path(tempfile.mkdtemp(prefix="prr-gd-", dir=_TMPROOT))
    try:
        d0 = pr_review.grader_digest(d)
        expect(set(d0) == set(pr_review.GRADER_PIN_FILES) and set(d0.values()) == {"missing"}, "digest all missing")
        for rel in pr_review.GRADER_PIN_FILES:
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text("x\n", encoding="utf-8")
        d1 = pr_review.grader_digest(d)
        expect("missing" not in d1.values(), "digest present")
        one = pr_review.GRADER_PIN_FILES[0]
        (d / one).write_text("y\n", encoding="utf-8")
        d2 = pr_review.grader_digest(d)
        expect([p for p in d1 if d1[p] != d2[p]] == [one], "digest changes only for the edited pin file")
        (d / one).unlink()
        expect(pr_review.grader_digest(d)[one] == "missing", "digest missing after delete")
    finally:
        _rm(d)
    print("fork fields ok")


def test_grader_pin_closure() -> None:  # WPF6 U1
    d = Path(tempfile.mkdtemp(prefix="prr-gc-", dir=_TMPROOT))
    try:
        sc = d / ".laiath" / "scripts"
        (sc / "pkg").mkdir(parents=True)
        (sc / "review_score.py").write_text(
            "import json\n\ndef f():\n    import foo\n    from pkg.mod import x\n", encoding="utf-8")
        (sc / "foo.py").write_text("import bar\n", encoding="utf-8")
        (sc / "bar.py").write_text("A = 1\n", encoding="utf-8")
        (sc / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (sc / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
        with (sc / "review_score.py").open("a", encoding="utf-8") as fh:  # subprocess targets (DA-25)
            fh.write('\nA = SCRIPTS / "sub_a.py"\nB = Path(__file__).with_name("sub_b.py")\nC = SCRIPTS / "nofile.py"\n')
        (sc / "sub_a.py").write_text('X = HERE / "sub_c.py"\n', encoding="utf-8")
        (sc / "sub_b.py").write_text("B = 1\n", encoding="utf-8")
        (sc / "sub_c.py").write_text("C = 1\n", encoding="utf-8")
        (sc / "pr_review.py").write_text("def broken(:\n", encoding="utf-8")
        (sc / "pr_impact.py").write_text("import nothere_pkg\n", encoding="utf-8")
        got = set(pr_review.grader_pin_files(d))
        want = {f".laiath/scripts/{n}" for n in ("foo.py", "bar.py", "pkg/__init__.py", "pkg/mod.py")}
        expect(want <= got and set(pr_review.GRADER_PIN_FILES) <= got, f"closure missing {sorted(want - got)}")
        sub = {f".laiath/scripts/sub_{x}.py" for x in "abc"}
        expect(sub <= got, f"subprocess targets not pinned {sorted(sub - got)}")
        expect(".laiath/scripts/nofile.py" not in got, "non-existing target pinned")
        bad = {p for p in got if Path(p).stem in ("json", "nothere_pkg") or "/json/" in p or "/nothere_pkg/" in p}
        expect(not bad, f"stdlib/unknown pinned {sorted(bad)}")
        expect(list(pr_review.grader_pin_files(d)) == sorted(got), "pin list sorted")
        d1 = pr_review.grader_digest(d)
        (sc / "bar.py").write_text("A = 2\n", encoding="utf-8")
        d2 = pr_review.grader_digest(d)
        expect([p for p in d1 if d1[p] != d2[p]] == [".laiath/scripts/bar.py"], "only bar.py digest changes")
        expect(d1[".laiath/scripts/pr_review.py"] != "missing", "syntax-error seed pinned (digested)")
    finally:
        _rm(d)
    root = Path(__file__).resolve().parents[3]
    real = set(pr_review.grader_pin_files(root))
    need = {f".laiath/scripts/{n}" for n in ("repo_ult.py", "regress_parity.py", "decide.py", "gap_record.py",
                                            "capabilities.py", "config_candidates.py",
                                            "validate_feature_registry.py", "common/git_context.py")}
    need.add(".claude/hooks/_option_pipeline.py")
    need |= {f".laiath/scripts/{n}" for n in ("per_test_run.py", "baseline_worktree.py", "gpu_free_mem.py",
                                              "host_ready.py", "local_sync.py")}
    expect(need <= real, f"real closure missing {sorted(need - real)}")
    # drift guard 2: a basename constant of an existing script in a closure file must be pinned or declared n/a
    names_tbl: dict = {  # {(closure file, name): "n/a: <reason>"}
        (".claude/hooks/_option_pipeline.py", "entries.py"):
            "n/a: _entries_module, used only by the Stop-hook register (open_work_state, register_open_state, "
            "register_user_text); no grader script calls it",
        (".laiath/scripts/validation_status.py", "__init__.py"):
            "n/a: a file-name comparison in the probe's module-name parser (pp.name == '__init__.py'); never run",
    }
    sdir = root / ".laiath" / "scripts"
    existing = {p.name for p in sdir.glob("*.py")}
    for rel in sorted(real):
        if not rel.endswith(".py"):
            continue
        try:
            tree = ast.parse((root / rel).read_bytes())
        except (OSError, SyntaxError, ValueError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in existing:
                ok = f".laiath/scripts/{n.value}" in real or (rel, n.value) in names_tbl
                expect(ok, f"unpinned script basename {n.value!r} at {rel}:{n.lineno}: pin it or add an n/a row")
    # drift guard: dynamic loaders in a closure file must be mapped to an extra or declared not reached
    table = {
        ".laiath/scripts/decide.py": ".claude/hooks/_option_pipeline.py",
        ".claude/hooks/_option_pipeline.py": "n/a: loads sibling hook helpers, not reached by the grader",
        ".laiath/scripts/perf_vs_base.py": "n/a: benchmark-only importlib use, not reached by the grader",
    }
    for rel in sorted(real):
        if not rel.endswith(".py"):
            continue
        try:
            tree = ast.parse((root / rel).read_bytes())
        except (OSError, SyntaxError, ValueError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                nm = getattr(n.func, "attr", None) or getattr(n.func, "id", None)
                if nm in ("spec_from_file_location", "import_module", "__import__"):
                    tgt = table.get(rel)
                    ok = tgt is not None and (tgt.startswith("n/a: ") or tgt in real)
                    expect(ok, f"unmapped dynamic loader {rel}:{n.lineno} ({nm}): map it in the drift table")
    print("grader pin closure ok")


def main() -> int:
    try:
        test_grader_pin_closure()
        test_fork_fields_and_grader_digest()
        test_fix19()
        test_fix18_nul_byte_diff()
        test_run_allowed_only()
        test_scope_findings()
        test_intake_and_dirty()
        test_offline_with_pr_metadata()
        test_harness_runtime()
        test_reintake_and_grader()
        test_rollback()
    finally:
        _cleanup()
    print("SUITE pr_review OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
