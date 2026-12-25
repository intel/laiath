# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr_fix: open / commit / advance / status (WPF2a, plan.md 10.1 steps 1,3,4,7; RTR-3/4/10/14/16/17).

A temp bare origin + clone, git run for real; no gh, no network, no loops. `pr_fix._run_intake` and
`pr_preflight.confirm` are replaced (the intake itself is pr_review's own test); every other subprocess is real git.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import pr_fix  # noqa: E402
import pr_review  # noqa: E402

TEST_RS = "#[test]\nfn a() { assert_eq!(1, 1); assert!(true); assert_ne!(1, 2); }\n"


def g(repo, *a):
    r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def put(repo, rel, text):
    p = Path(repo) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def score(**o):
    s = {"schema": "x", "head_sha": None, "status": "FAIL", "verdict": "REQUEST-CHANGES", "fail_basis": "defect",
         "defects": [], "findings": [], "claim_cases": [], "reach": [], "ult": {"new_failures": []},
         "unproven": []}
    s.update(o)
    return s


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LAIATH_TMP_ROOT", str(tmp_path / "tmp"))
    for k, v in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@t"), ("GIT_COMMITTER_NAME", "t"),
                 ("GIT_COMMITTER_EMAIL", "t@t")):
        monkeypatch.setenv(k, v)
    origin, repo = tmp_path / "origin.git", tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(repo)], check=True, capture_output=True)
    put(repo, "src/a.rs", "fn a() {}\n")
    put(repo, "src/b.rs", "fn b() {}\n")
    put(repo, "tests/x.rs", TEST_RS)
    put(repo, "tests/y.rs", TEST_RS)
    put(repo, "laiath/crates/laiath-kernels/sycl/k.sycl", "kernel\n")
    put(repo, ".laiath/foo.txt", "g\n")
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", "init")
    head = g(repo, "rev-parse", "HEAD")
    task = repo / "task"
    task.mkdir()
    (task / "scope").mkdir()
    (task / "pr-intake.json").write_text(json.dumps({
        "number": 7, "head_sha": head, "base_tip_sha": head, "base_ref": "main", "remote": "origin",
        "head_ref": "feat", "head_repo": "o/r", "base_repo": "o/r", "cross_repository": False,
        "maintainer_can_modify": True}), encoding="utf-8")
    (task / "scope" / "pr-scope.json").write_text(json.dumps(
        {"pr": {"head_sha": head, "merge_base": head, "body": "b"}, "claims": [1]}), encoding="utf-8")
    groot = tmp_path / "groot"
    put(groot, ".laiath/pr-review-policy.json", "{}\n")
    monkeypatch.setattr(pr_fix, "_grader_root", lambda: groot)
    e = type("E", (), {})()
    e.repo, e.task, e.head, e.groot = repo, task, head, groot
    return e


def write_score(e, **o):
    o.setdefault("head_sha", e.head)
    (e.task / "review-score.json").write_text(json.dumps(score(**o)), encoding="utf-8")


def run(*argv):
    return pr_fix.main([str(a) for a in argv])


def fix_of(e):
    return json.loads((e.task / "pr-fix.json").read_text(encoding="utf-8"))


FINDINGS = [{"sev": "HIGH", "loc": "src/a.rs:10", "rv": "RV-3", "text": "t"},
            {"sev": "MED", "loc": "tests/x.rs:5", "rv": "RV-12", "text": "t"},
            {"sev": "LOW", "loc": "src/b.rs:1", "rv": "RV-14", "text": "t"}]


def open_ok(e, capsys, **o):
    write_score(e, findings=FINDINGS, **o)
    assert run("open", e.task) == 0
    capsys.readouterr()
    return fix_of(e)


# ------------------------------------------------------------------------------------------------ open

def test_open_refuses_pass_and_draft(env, capsys):
    write_score(env, status="PASS", verdict="APPROVE")
    assert run("open", env.task) == 1
    assert "REFUSED fix-not-failed" in capsys.readouterr().out
    write_score(env, draft=True)
    assert run("open", env.task) == 1
    write_score(env, head_sha="b" * 40)
    assert run("open", env.task) == 1
    assert not (env.task / "pr-fix.json").exists()


def test_open_writes_item_objects_pin_and_branch(env, capsys):
    fix = open_ok(env, capsys, defects=["harness-touched", "F<mark"],
                  claim_cases=[{"id": "C01", "state": "fail"}, {"id": "C02", "state": "pass"}],
                  reach=[{"key": "Q:ar", "status": "REGRESSED"}, {"key": "G:ar", "status": "UNRUN"}],
                  ult={"new_failures": ["t1 a::b"]},
                  unproven=[{"item": "R9", "reason": "no gpu"}])
    items = {i["id"]: i for i in fix["rounds"][0]["items"]}
    assert set(items) == {"hard:F<mark", "RV-3", "RV-12", "case:C01", "key:Q:ar", "ult:1", "unproven:R9"}
    assert items["RV-3"] == {"id": "RV-3", "kind": "finding", "sev": "HIGH", "ref": "src/a.rs"}
    assert "hard:harness-touched" not in items
    assert fix["fix_branch"] == f"laiath-review/pr-7-{env.head[:8]}-r1"
    assert Path(fix["worktree"]).is_dir() and Path(fix["worktree"]).name == f"laiath-prfix-task-{env.head[:8]}"
    assert g(fix["worktree"], "rev-parse", "--abbrev-ref", "HEAD") == fix["fix_branch"]
    assert fix["grader_pin"] == pr_review.grader_digest(env.groot)
    assert fix["state"] == "open" and fix["mode"] == "push"
    assert (env.task / "review-score.round-1.json").is_file()


def test_branch_takes_r2_when_r1_exists(env, capsys):
    g(env.repo, "branch", f"laiath-review/pr-7-{env.head[:8]}-r1")
    fix = open_ok(env, capsys)
    assert fix["fix_branch"].endswith("-r2")


def test_branch_takes_r2_when_r1_exists_only_on_remote(env, capsys):
    r1 = f"laiath-review/pr-7-{env.head[:8]}-r1"
    g(env.repo, "push", "-q", "origin", f"{env.head}:refs/heads/{r1}")
    assert g(env.repo, "branch", "--list", r1) == ""
    fix = open_ok(env, capsys)
    assert fix["fix_branch"].endswith("-r2")


def test_open_skips_open_after_fix_defects(env, capsys):
    fix = open_ok(env, capsys, defects=["open-after-fix:RV-3", "F<mark"])
    ids = {i["id"] for i in fix["rounds"][0]["items"]}
    assert "hard:F<mark" in ids and not any(i.startswith("hard:open-after-fix") for i in ids)


def test_open_only_harness_touched_is_exhausted(env, capsys):
    write_score(env, defects=["harness-touched"])
    assert run("open", env.task) == 1
    assert "REFUSED fix-no-progress" in capsys.readouterr().out
    assert fix_of(env)["state"] == "exhausted"


def test_open_at_bound_is_exhausted(env, capsys):
    fix = open_ok(env, capsys)
    fix["rounds"].append(dict(fix["rounds"][0], n=2, commits=["c" * 40], fix_head=env.head))
    pr_fix.save_fix(env.task, fix)
    assert run("open", env.task) == 1
    assert "REFUSED fix-bound" in capsys.readouterr().out
    assert fix_of(env)["state"] == "exhausted"
    assert run("open", env.task) == 1  # stays refused


def test_open_same_items_after_commitless_round_is_exhausted(env, capsys):
    open_ok(env, capsys)
    assert run("open", env.task) == 1
    assert "REFUSED fix-no-progress" in capsys.readouterr().out
    assert fix_of(env)["state"] == "exhausted"


def test_open_with_commits_pending_advance_is_refused(env, capsys):
    fix = open_ok(env, capsys)
    fix["rounds"][0]["commits"] = ["c" * 40]
    pr_fix.save_fix(env.task, fix)
    assert run("open", env.task) == 1
    assert "REFUSED fix-round-pending" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ commit

def commit(e, *extra, items="RV-3", msg="fix"):
    return run("commit", e.task, "--items", items, "--message", msg, *extra)


def refused(capsys, code):
    out = capsys.readouterr().out
    assert f"REFUSED {code}" in out, out


def assert_nothing_committed(fix):
    wt = fix["worktree"]
    assert g(wt, "rev-parse", "HEAD") == fix["original_head_sha"]
    assert g(wt, "diff", "--cached", "--name-only") == ""
    assert fix_of_commits(fix) == []


def fix_of_commits(fix):
    return fix["rounds"][-1]["commits"]


def test_commit_refuses_grader_path(env, capsys):
    fix = open_ok(env, capsys)
    put(fix["worktree"], ".laiath/foo.txt", "changed\n")
    assert commit(env) == 1
    refused(capsys, "fix-grader")
    assert_nothing_committed(fix)


def test_commit_refuses_kernel_file(env, capsys):
    fix = open_ok(env, capsys)
    put(fix["worktree"], "laiath/crates/laiath-kernels/sycl/k.sycl", "kernel2\n")
    assert commit(env) == 1
    refused(capsys, "fix-kernel")
    assert_nothing_committed(fix)


def test_commit_refuses_test_marker_drop(env, capsys):
    fix = open_ok(env, capsys)
    put(fix["worktree"], "tests/x.rs", "#[test]\nfn a() { assert_eq!(1, 1); }\n")
    assert commit(env) == 1
    refused(capsys, "fix-weakens-test")
    assert_nothing_committed(fix)
    put(fix["worktree"], "tests/x.rs", TEST_RS.replace("#[test]", "#[test]\n#[ignore]"))
    assert commit(env) == 1
    refused(capsys, "fix-weakens-test")


def test_commit_refuses_deleted_test_file(env, capsys):
    fix = open_ok(env, capsys)
    (Path(fix["worktree"]) / "tests" / "y.rs").unlink()
    assert commit(env) == 1
    refused(capsys, "fix-weakens-test")
    assert_nothing_committed(fix)


def test_commit_refuses_deleted_cited_path(env, capsys):
    fix = open_ok(env, capsys)
    (Path(fix["worktree"]) / "src" / "a.rs").unlink()  # RV-3 cites src/a.rs
    assert commit(env) == 1
    refused(capsys, "fix-deletes-cited")
    assert_nothing_committed(fix)


def test_commit_refuses_outside_and_changed_grader(env, capsys):
    fix = open_ok(env, capsys)
    assert commit(env, "--files", "../escape.txt") == 1
    refused(capsys, "fix-outside")
    put(fix["worktree"], "src/b.rs", "fn b() { 1; }\n")
    put(env.groot, ".laiath/pr-review-policy.json", "{\"x\": 1}\n")
    assert commit(env) == 1
    refused(capsys, "grader-changed")
    assert_nothing_committed(fix)


def test_commit_unknown_item_and_empty(env, capsys):
    fix = open_ok(env, capsys)
    assert commit(env, items="RV-99") == 1
    refused(capsys, "fix-item-unknown")
    assert commit(env) == 1
    refused(capsys, "fix-empty")
    assert_nothing_committed(fix)


def test_commit_changed_assert_same_count_commits(env, capsys):
    fix = open_ok(env, capsys)
    put(fix["worktree"], "tests/x.rs", TEST_RS.replace("assert_eq!(1, 1)", "assert_eq!(2, 2)"))
    put(fix["worktree"], "src/a.rs", "fn a() { 1; }\n")
    assert commit(env, "--files", "tests/x.rs", "src/a.rs", items="RV-3,RV-12", msg="fix a") == 0
    sha = g(fix["worktree"], "rev-parse", "HEAD")
    assert sha != env.head and fix_of(env)["rounds"][0]["commits"] == [sha]
    body = g(fix["worktree"], "log", "-1", "--format=%B")
    assert "Review-Fix-Of: PR #7 round 1 items RV-3,RV-12" in body


# ------------------------------------------------------------------------------------------------ advance

def _fake_intake(e, calls):
    def fake(task_dir, head, base, number, remote):
        calls.append((head, base, number, remote))
        intake = json.loads((task_dir / "pr-intake.json").read_text(encoding="utf-8"))
        for k in pr_fix.INTAKE_FIX_KEYS:
            intake.pop(k, None)
        intake.update(head_sha=head, base_ref=base)
        (task_dir / "pr-intake.json").write_text(json.dumps(intake), encoding="utf-8")
        return 0, "intake ok"
    return fake


def committed(e, capsys):
    fix = open_ok(e, capsys)
    put(fix["worktree"], "src/a.rs", "fn a() { 1; }\n")
    assert commit(e) == 0
    capsys.readouterr()
    return fix_of(e)


def test_advance_repins_keeps_intake_keys_and_carries_confirm(env, monkeypatch, capsys):
    fix = committed(env, capsys)
    fix_head = fix["rounds"][0]["commits"][0]
    calls, carried = [], []
    monkeypatch.setattr(pr_fix, "_run_intake", _fake_intake(env, calls))
    monkeypatch.setattr(pr_fix.pr_preflight, "confirm",
                        lambda td, ans, quote, src, carried_from=None: carried.append((ans, quote, src, carried_from)) or 0)
    (env.task / "pr-run-confirm.json").write_text(json.dumps(
        {"answer": "confirm", "quote": "yes run", "head_sha": env.head}), encoding="utf-8")
    assert run("advance", env.task) == 0
    out = capsys.readouterr().out
    assert f"NEXT pr_impact.py scan {env.task.as_posix()}" in out
    assert calls == [(fix_head, env.head, 7, "origin")]
    intake = json.loads((env.task / "pr-intake.json").read_text(encoding="utf-8"))
    assert intake["head_sha"] == fix_head and intake["base_ref"] == "main"
    assert (intake["head_ref"], intake["head_repo"], intake["base_repo"], intake["cross_repository"],
            intake["maintainer_can_modify"]) == ("feat", "o/r", "o/r", False, True)
    scope = json.loads((env.task / "scope" / "pr-scope.json").read_text(encoding="utf-8"))
    old = json.loads((env.task / "scope" / "pr-scope.round-1.json").read_text(encoding="utf-8"))
    assert scope["pr"]["head_sha"] == fix_head and old["pr"]["head_sha"] == env.head
    scope["pr"]["head_sha"] = env.head
    assert scope == old  # nothing else changed
    assert carried == [("confirm", "yes run", "fix-round", env.head)]
    assert fix_of(env)["rounds"][0]["fix_head"] == fix_head


def test_advance_never_carries_a_decline(env, monkeypatch, capsys):
    committed(env, capsys)
    carried = []
    monkeypatch.setattr(pr_fix, "_run_intake", _fake_intake(env, []))
    monkeypatch.setattr(pr_fix.pr_preflight, "confirm", lambda *a, **k: carried.append(a) or 0)
    (env.task / "pr-run-confirm.json").write_text(json.dumps(
        {"answer": "decline", "quote": "no", "head_sha": env.head}), encoding="utf-8")
    assert run("advance", env.task) == 0
    assert carried == []


def test_advance_prints_refused_when_the_carry_is_refused(env, monkeypatch, capsys):
    committed(env, capsys)
    monkeypatch.setattr(pr_fix, "_run_intake", _fake_intake(env, []))
    monkeypatch.setattr(pr_fix.pr_preflight, "confirm", lambda *a, **k: 2)
    (env.task / "pr-run-confirm.json").write_text(json.dumps(
        {"answer": "confirm", "quote": "yes run", "head_sha": env.head}), encoding="utf-8")
    assert run("advance", env.task) == 0
    assert "run_confirm_carried=refused" in capsys.readouterr().out


def test_advance_refuses_changed_grader_before_intake(env, monkeypatch, capsys):
    committed(env, capsys)
    calls = []
    monkeypatch.setattr(pr_fix, "_run_intake", _fake_intake(env, calls))
    put(env.groot, ".laiath/pr-review-policy.json", "{\"x\": 2}\n")
    assert run("advance", env.task) == 1
    refused(capsys, "grader-changed")
    assert calls == []


def test_advance_without_commit_is_refused_and_status_prints(env, capsys):
    open_ok(env, capsys)
    assert run("advance", env.task) == 1
    refused(capsys, "fix-no-commit")
    assert run("status", env.task) == 0
    out = capsys.readouterr().out
    assert "PR-FIX-STATUS state=open rounds=1/2" in out and "round 1:" in out


# ------------------------------------------------------------------------------------------------ allowlist

@pytest.mark.parametrize("argv", [
    ["git", "push", "origin", "--force", "x"],
    ["git", "push", "-f", "origin", "x"],
    ["git", "push", "--force-with-lease", "origin", "x"],
    ["git", "push", "origin", "+abc:refs/heads/x"],
    ["git", "reset", "--hard"],
    ["git", "-C", "w", "checkout", "x"],
    ["gh", "pr", "merge", "1"],
    ["python", "/elsewhere/x.py"],
    ["rm", "-rf", "x"],
])
def test_argv_allowlist_refuses(argv):
    with pytest.raises(pr_review.DisallowedArgv):
        pr_fix.check_fix_argv(argv)


@pytest.mark.parametrize("argv", [
    ["git", "-C", "w", "push", "origin", "abc:refs/heads/x"],
    ["git", "worktree", "add", "-b", "b", "w", "abc"],
    ["git", "-c", "user.name=x", "commit", "-m", "m"],
    ["gh", "pr", "create", "--title", "t"],
    ["gh", "pr", "view", "1"],
])
def test_argv_allowlist_allows(argv):
    pr_fix.check_fix_argv(argv)
