# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr_fix publish / close-original (WPF2b, plan.md 10.6; RTR-6/7/8/9/11/12).

A temp bare origin (named o/r.git so its url names base_repo `o/r`) + a clone, git run for real. `gh` is replaced by a
scripted stub inside `pr_fix.run_fix` that records every argv. No network, no loops: every retry is one explicit call.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import pr_fix  # noqa: E402
import pr_preflight  # noqa: E402

REAL_RUN = pr_fix.run_fix
BRANCH = "laiath-review/pr-7-aaaaaaaa-r1"
NEW_URL = "https://github.com/o/r/pull/9"


def g(repo, *a):
    r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def put(repo, rel, data):
    p = Path(repo) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())


def cp(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class Env:
    pass


def build(tmp_path, monkeypatch, mode="push", head_ref="feat", binary=False, base_repo="o/r"):
    for k, v in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@t"), ("GIT_COMMITTER_NAME", "t"),
                 ("GIT_COMMITTER_EMAIL", "t@t")):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("LAIATH_HEADLESS_GOAL", raising=False)
    origin, repo = tmp_path / "o" / "r.git", tmp_path / "repo"
    origin.parent.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(repo)], check=True, capture_output=True)
    put(repo, "src/a.rs", "fn a() {}\n")
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", "base")
    a = g(repo, "rev-parse", "HEAD")
    g(repo, "push", "-q", "origin", f"{a}:refs/heads/main", f"{a}:refs/heads/feat")
    put(repo, "src/a.rs", "fn a() { 1; }\n")
    if binary:
        put(repo, "bin/tool.exe", b"MZ\x00\x00")
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", "fix")
    f = g(repo, "rev-parse", "HEAD")
    task = repo / "task"
    task.mkdir()
    (task / "pr-intake.json").write_text(json.dumps({"number": 7, "head_sha": a, "merge_base": a, "title": "T"}))
    groot = tmp_path / "groot"
    put(groot, ".laiath/pr-review-policy.json", "{}\n")
    monkeypatch.setattr(pr_fix, "_grader_root", lambda: groot)
    fix = {"schema": pr_fix.SCHEMA, "number": 7, "original_head_sha": a, "base_ref": "main", "base_repo": base_repo,
           "head_ref": head_ref, "head_repo": "o/r", "mode": mode, "fix_branch": BRANCH, "remote": "origin",
           "worktree": str(repo), "grader_pin": pr_fix.pr_review.grader_digest(groot), "state": "open",
           "rounds": [{"n": 1, "head_before": a, "items": [{"id": "RV-3"}], "commits": [f], "fix_head": f,
                       "cannot": []}],
           "publish": {"state": "pending", "attempts": 0, "steps": {}, "range": None, "ref": None,
                       "new_pr_url": None, "comment_url": None, "error": None},
           "close_after_merge": {"original": 7, "new_pr": None, "state": "waiting"}}
    (task / "pr-fix.json").write_text(json.dumps(fix))
    (task / "review-score.json").write_text(json.dumps({"status": "PASS", "head_sha": f}))
    e = Env()
    e.repo, e.task, e.a, e.f, e.origin, e.groot = repo, task, a, f, origin, groot
    e.calls, e.pushes = [], []
    e.st = {"orig": {"state": "OPEN", "headRefOid": a}, "new": {"state": "MERGED"}, "created": False,
            "comment_fail": False}
    confirm(e)

    def fake(argv, cwd=None, timeout=600):
        if argv[0] != "gh":
            if "push" in argv:
                e.pushes.append(argv)
            return REAL_RUN(argv, cwd=cwd, timeout=timeout)
        r = argv[1:]
        e.calls.append(r)
        if r[:2] == ["pr", "view"]:
            if r[2] == "7":
                return cp(0, json.dumps(e.st["orig"]))
            if r[2] == "9":
                return cp(0, json.dumps(e.st["new"]))
            if r[2] == BRANCH and e.st["created"]:
                return cp(0, json.dumps({"url": NEW_URL, "state": "OPEN"}))
            return cp(1, "", "no pull requests found")
        if r[:2] == ["pr", "create"]:
            e.st["created"] = True
            return cp(0, NEW_URL + "\n")
        if r[:2] == ["pr", "comment"]:
            return cp(1, "", "boom") if e.st["comment_fail"] else cp(0, "https://github.com/o/r/pull/7#c1\n")
        return cp(0, "")

    monkeypatch.setattr(pr_fix, "run_fix", fake)
    return e


def confirm(e, **o):
    c = {"schema": pr_preflight.PUBLISH_SCHEMA, "answer": "allow", "quote": "ok", "source": "ask", "mode": "push",
         "pr_number": 7, "head_sha": e.a}
    c.update(o)
    (e.task / pr_preflight.PUBLISH_FILE).write_text(json.dumps(c))


def fix_of(e):
    return json.loads((e.task / "pr-fix.json").read_text())


def publish(e, capsys):
    rc = pr_fix.main(["publish", str(e.task)])
    return rc, capsys.readouterr().out


def refused(e, capsys, code):
    before = (e.task / "pr-fix.json").read_text()
    rc, out = publish(e, capsys)
    assert rc == 1 and f"REFUSED {code}" in out, out
    assert (e.task / "pr-fix.json").read_text() == before  # nothing written
    assert e.pushes == [] and not [c for c in e.calls if c[:2] in (["pr", "create"], ["pr", "comment"])]


def verbs(e):
    return [" ".join(c[:2]) for c in e.calls]


def test_no_confirm_is_unauthorized(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    (e.task / pr_preflight.PUBLISH_FILE).unlink()
    refused(e, capsys, "publish-unauthorized")


def test_confirm_for_other_pr_or_head_is_stale(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    confirm(e, pr_number=8)
    refused(e, capsys, "publish-confirm-stale")
    confirm(e, head_sha="0" * 40)
    refused(e, capsys, "publish-confirm-stale")


def test_headless_source_needs_the_env(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    confirm(e, source="headless")
    refused(e, capsys, "publish-unauthorized")
    monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "1")
    rc, out = publish(e, capsys)
    assert rc == 0 and "state=pushed" in out


def test_declined_makes_no_write_call(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    confirm(e, answer="decline")
    rc, out = publish(e, capsys)
    assert rc == 0 and fix_of(e)["publish"]["state"] == "declined"
    assert e.pushes == [] and e.calls == []


def test_not_a_pass_is_refused(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    (e.task / "review-score.json").write_text(json.dumps({"status": "FAIL", "head_sha": e.f}))
    refused(e, capsys, "publish-not-passed")


def test_grader_changed(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    put(e.groot, ".laiath/pr-review-policy.json", "{\"x\": 1}\n")
    refused(e, capsys, "grader-changed")


def test_no_matching_remote(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch, base_repo="x/y")
    refused(e, capsys, "publish-remote-unknown")


@pytest.mark.parametrize("ref", ["main", "master", "release/1.0", "releases/x"])
def test_protected_refs_refused(tmp_path, monkeypatch, capsys, ref):
    e = build(tmp_path, monkeypatch, head_ref=ref)
    refused(e, capsys, "publish-protected-ref")


def test_pr_closed_or_moved_is_terminal(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    e.st["orig"] = {"state": "CLOSED", "headRefOid": e.a}
    rc, out = publish(e, capsys)
    pub = fix_of(e)["publish"]
    assert rc == 1 and pub["state"] == "failed" and pub["error"].startswith("pr-moved CLOSED") and e.pushes == []
    e.st["orig"] = {"state": "OPEN", "headRefOid": e.a}  # even a repaired PR: terminal
    refused(e, capsys, "publish-terminal")
    e2 = build(tmp_path / "two", monkeypatch)
    e2.st["orig"] = {"state": "OPEN", "headRefOid": "b" * 40}
    rc, out = publish(e2, capsys)
    assert rc == 1 and fix_of(e2)["publish"]["error"].startswith("pr-moved OPEN bbbbbbbbbbbb")


def test_binary_in_range_is_refused(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch, binary=True)
    refused(e, capsys, "publish-embargo-binary")


def test_push_ff_records_range(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    rc, out = publish(e, capsys)
    pub = fix_of(e)["publish"]
    assert rc == 0 and pub["state"] == "pushed" and pub["ref"] == "feat"
    assert pub["range"] == {"from": e.a, "to": e.f, "commits": [e.f]}
    assert g(e.origin, "rev-parse", "refs/heads/feat") == e.f
    assert len(e.pushes) == 1 and not any("+" in x for x in e.pushes[0])
    assert fix_of(e)["remote"] == "origin"


def test_push_landed_but_unsaved_is_an_already_done_push(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    g(e.repo, "push", "-q", "origin", f"{e.f}:refs/heads/feat")  # the push landed; steps.push was never saved
    e.st["orig"] = {"state": "OPEN", "headRefOid": e.f}
    rc, out = publish(e, capsys)
    pub = fix_of(e)["publish"]
    assert rc == 0 and pub["state"] == "pushed" and "pr-moved" not in str(pub["error"])
    assert pub["steps"]["push"] == {"sha": e.f, "skipped": True} and e.pushes == []


def _diverge(e):
    c = e.repo.parent / "other"
    # -b feat: the bare origin's HEAD names the unborn default branch (master when init.defaultBranch is unset),
    # so a plain clone checks out nothing and the push below would be a non-fast-forward root commit
    subprocess.run(["git", "clone", "-q", "-b", "feat", str(e.origin), str(c)], check=True, capture_output=True)
    put(c, "src/z.rs", "z\n")
    g(c, "add", "-A")
    g(c, "commit", "-q", "-m", "z")
    g(c, "push", "-q", "origin", "HEAD:refs/heads/feat")
    return c


def test_push_rejected_then_retry_then_terminal(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch)
    c = _diverge(e)
    rc, _ = publish(e, capsys)
    pub = fix_of(e)["publish"]
    assert rc == 1 and pub["state"] == "failed" and pub["attempts"] == 1 and pub["error"].startswith("push:")
    g(c, "push", "-q", "-f", "origin", f"{e.a}:refs/heads/feat")  # the remote is repaired: the retry succeeds
    rc, out = publish(e, capsys)
    assert rc == 0 and fix_of(e)["publish"]["state"] == "pushed" and fix_of(e)["publish"]["error"] is None
    e2 = build(tmp_path / "two", monkeypatch)
    _diverge(e2)
    assert publish(e2, capsys)[0] == 1
    assert publish(e2, capsys)[0] == 1
    assert fix_of(e2)["publish"]["attempts"] == 2
    e2.pushes.clear()  # refused() asserts no push / pr write during the refused call itself
    e2.calls.clear()
    refused(e2, capsys, "publish-terminal")


def test_new_pr_creates_and_comments_once_across_a_rerun(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch, mode="new-pr")
    e.st["comment_fail"] = True
    rc, _ = publish(e, capsys)
    pub = fix_of(e)["publish"]
    assert rc == 1 and pub["state"] == "failed" and pub["attempts"] == 1 and "push" in pub["steps"]
    assert pub["steps"]["pr_create"]["url"] == NEW_URL
    assert g(e.origin, "rev-parse", f"refs/heads/{BRANCH}") == e.f
    e.st["comment_fail"] = False
    rc, out = publish(e, capsys)
    f = fix_of(e)
    assert rc == 0 and f["publish"]["state"] == "pr-opened" and f["close_after_merge"] == {
        "original": 7, "new_pr": 9, "state": "waiting"}
    assert len(e.pushes) == 1  # the rerun skipped the recorded push
    assert verbs(e).count("pr create") == 1
    assert verbs(e).count("pr comment") == 2  # the failed one and the successful one: never a third
    assert f["publish"]["comment_url"].endswith("#c1")


def test_new_pr_existing_remote_branch_other_sha_refused(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch, mode="new-pr")
    g(e.repo, "push", "-q", "origin", f"{e.a}:refs/heads/{BRANCH}")
    refused(e, capsys, "publish-branch-exists")


def test_close_original_waiting_closes_and_moved(tmp_path, monkeypatch, capsys):
    e = build(tmp_path, monkeypatch, mode="new-pr")
    assert publish(e, capsys)[0] == 0
    capsys.readouterr()
    e.st["new"] = {"state": "OPEN"}
    assert pr_fix.main(["close-original", str(e.task)]) == 0
    assert "WAITING new PR #9 not merged" in capsys.readouterr().out
    assert "pr close" not in verbs(e) and fix_of(e)["close_after_merge"]["state"] == "waiting"
    e.st["new"] = {"state": "MERGED"}
    assert pr_fix.main(["close-original", str(e.task)]) == 0
    close = [c for c in e.calls if c[:2] == ["pr", "close"]]
    assert len(close) == 1 and close[0][close[0].index("--comment") + 1] == "superseded by #9"
    assert fix_of(e)["close_after_merge"]["state"] == "closed"

    e2 = build(tmp_path / "two", monkeypatch, mode="new-pr")
    assert publish(e2, capsys)[0] == 0
    e2.st["orig"] = {"state": "OPEN", "headRefOid": "c" * 40}
    assert pr_fix.main(["close-original", str(e2.task)]) == 0
    assert "pr close" not in verbs(e2)
    assert fix_of(e2)["close_after_merge"]["state"] == "moved"
    assert [c for c in e2.calls if c[:2] == ["pr", "comment"]][-1][2] == "7"


def test_remote_listing_is_allowed_but_not_remote_add():
    pr_fix.check_fix_argv(["git", "-C", "x", "remote"])
    pr_fix.check_fix_argv(["git", "-C", "x", "remote", "get-url", "origin"])
    with pytest.raises(pr_fix.pr_review.DisallowedArgv):
        pr_fix.check_fix_argv(["git", "-C", "x", "remote", "add", "a", "b"])
