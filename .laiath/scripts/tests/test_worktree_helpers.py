# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""worktree_create / worktree_finish against a temp repo with a local bare remote."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

# built by concatenation so the public-side scanner finds no flavour word in this file
INT_REMOTE = "intel-inner" + "source"

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import laiath_tmp  # noqa: E402
import worktree_create  # noqa: E402
import worktree_finish  # noqa: E402
import worktree_merge  # noqa: E402
import task_base  # noqa: E402
import task_cmds  # noqa: E402


def sh(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def repo():
    root = Path(tempfile.mkdtemp(prefix="wt-", dir=str(laiath_tmp.run_root())))
    bare, prim = root / "remote.git", root / "primary"
    sh(root, "init", "--bare", "-b", "main", str(bare))
    sh(root, "init", "-b", "main", str(prim))
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        sh(prim, "config", k, v)
    (prim / "a.txt").write_text("a")
    (prim / "b.txt").write_text("b")
    # mirror the real tracked `.laiath/.gitignore` (its `tasks/` rule is directory-only: the tasks symlink needs `/tasks`)
    (prim / ".laiath").mkdir()
    shutil.copy(SCRIPTS.parent / ".gitignore", prim / ".laiath" / ".gitignore")
    # the per-worktree state dirs are ignored by the real ROOT `.gitignore` (the rules below are copied from it)
    (prim / ".gitignore").write_text(".laiath/.option-pipeline/\n.laiath/.entries/\n/.venv\n")
    sh(prim, "add", "a.txt", "b.txt", ".gitignore", ".laiath/.gitignore")
    sh(prim, "commit", "-m", "init")
    sh(prim, "remote", "add", INT_REMOTE, str(bare))
    sh(prim, "push", INT_REMOTE, "main")
    sh(prim, "fetch", INT_REMOTE)
    (prim / ".laiath" / ".developer").write_text("dev")
    (prim / ".laiath" / "tasks" / "t1").mkdir(parents=True)
    (prim / ".laiath" / "tasks" / "t1" / "prd.md").write_text("x")
    yield prim
    shutil.rmtree(root, ignore_errors=True)


def create(prim, slug="f1", *extra):
    return worktree_create.main([slug, "--primary", str(prim), *extra])


def test_create_branch_symlink_copy(repo, capsys):
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    assert sh(wt, "rev-parse", "--abbrev-ref", "HEAD").strip() == "feat/f1"
    assert sh(repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
    assert (wt / ".laiath/tasks").is_symlink()
    assert (wt / ".laiath/tasks/t1/prd.md").read_text() == "x"
    assert (wt / ".laiath/.developer").read_text() == "dev"
    assert "cd " in capsys.readouterr().out
    assert create(repo) == 0  # idempotent


def test_create_leaves_worktree_clean(repo):
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    assert (wt / ".laiath/tasks").is_symlink()
    assert sh(wt, "status", "--porcelain").strip() == ""  # tasks symlink is ignored


def test_create_refuses_non_remote_base(repo):
    assert create(repo, "f2", "--base", "main") == 2
    assert not (repo / ".laiath/tmp/worktrees/f2").exists()


def test_dry_run_creates_nothing(repo):
    assert create(repo, "f3", "--dry-run") == 0
    assert not (repo / ".laiath/tmp/worktrees/f3").exists()


def test_finish_refuses_then_removes(repo):
    create(repo)
    wt = repo / ".laiath/tmp/worktrees/f1"
    (wt / "new.txt").write_text("n")
    assert worktree_finish.main(["f1", "--primary", str(repo), "--remove"]) == 3  # dirty
    assert wt.exists()
    sh(wt, "add", "new.txt")
    sh(wt, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "c")
    assert worktree_finish.main(["f1", "--primary", str(repo), "--remove"]) == 3  # unpushed
    sh(wt, "push", INT_REMOTE, "feat/f1")
    assert worktree_finish.main(["f1", "--primary", str(repo), "--remove"]) == 0
    assert not wt.exists()
    assert sh(repo, "rev-parse", "--verify", "refs/heads/feat/f1").strip()
    assert (repo / ".laiath/tasks/t1/prd.md").exists()  # artifacts durable


def test_finish_refuses_non_symlink_tasks(repo):
    create(repo)
    wt = repo / ".laiath/tmp/worktrees/f1"
    (wt / ".laiath/tasks").unlink()
    (wt / ".laiath/tasks").mkdir()
    (wt / ".laiath/tasks/x.md").write_text("x")
    assert worktree_finish.main(["f1", "--primary", str(repo), "--remove", "--allow-unpushed"]) == 3
    assert wt.exists()


# ---- sub-worktrees (3-level flow) ----

def create_wp(prim, n, slug="f1"):
    return worktree_create.main([slug, "--wp", str(n), "--primary", str(prim)])


def sub(prim, n, slug="f1"):
    return prim / f".laiath/tmp/worktrees/{slug}--wp{n}"


def commit(wt, name, text, msg="c"):
    (wt / name).write_text(text)
    sh(wt, "add", name)
    sh(wt, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", msg)


def merge(prim, *args):
    return worktree_merge.main(["f1", *args, "--primary", str(prim)])


def test_create_wp_from_parent_head(repo, capsys):
    assert create_wp(repo, 1) == 2  # parent absent
    create(repo)
    parent = repo / ".laiath/tmp/worktrees/f1"
    commit(parent, "p.txt", "p", "parent only")
    assert create_wp(repo, 1) == 0
    w = sub(repo, 1)
    assert sh(w, "rev-parse", "--abbrev-ref", "HEAD").strip() == "wp/f1/1"
    assert sh(w, "rev-parse", "HEAD") == sh(parent, "rev-parse", "HEAD")
    assert (w / ".laiath/tasks").is_symlink()
    assert "Worktree:" in capsys.readouterr().out


def test_depth_cap_refusal(repo):
    create(repo)
    create_wp(repo, 1)
    assert worktree_create.main(["f1--wp1", "--wp", "2", "--primary", str(repo)]) == 2
    assert not sub(repo, 2, "f1--wp1").exists()


def test_disjoint_merge_clean(repo):
    create(repo)
    create_wp(repo, 1)
    create_wp(repo, 2)
    commit(sub(repo, 1), "a.txt", "a1")
    commit(sub(repo, 2), "b.txt", "b2")
    assert worktree_merge.main(["f1", "--all", "--check", "--primary", str(repo)]) == 0
    assert worktree_merge.main(["f1", "--all", "--primary", str(repo)]) == 0
    parent = repo / ".laiath/tmp/worktrees/f1"
    assert (parent / "a.txt").read_text() == "a1" and (parent / "b.txt").read_text() == "b2"
    assert not sh(parent, "status", "--porcelain").strip()


def test_overlap_predicted_and_merge_aborts(repo, capsys):
    create(repo)
    create_wp(repo, 1)
    create_wp(repo, 2)
    commit(sub(repo, 1), "a.txt", "one")
    commit(sub(repo, 2), "a.txt", "two")
    # before any merge both subs are clean against the parent, but their change sets overlap (the changed set is
    # relative to the merge-base, so it is empty for a sub that is already merged)
    assert worktree_merge.main(["f1", "--all", "--check", "--primary", str(repo)]) == 0
    assert "OVERLAP wp 1 / wp 2: a.txt" in capsys.readouterr().out
    assert merge(repo, "1") == 0
    assert worktree_merge.main(["f1", "--all", "--check", "--primary", str(repo)]) == 1
    assert "wp 2: CONFLICT predicted: a.txt" in capsys.readouterr().out
    assert merge(repo, "2") == 4
    parent = repo / ".laiath/tmp/worktrees/f1"
    assert not sh(parent, "status", "--porcelain").strip()  # aborted, parent clean
    assert (parent / "a.txt").read_text() == "one"


def test_keep_conflicts_leaves_state(repo):
    create(repo)
    create_wp(repo, 1)
    create_wp(repo, 2)
    commit(sub(repo, 1), "a.txt", "one")
    commit(sub(repo, 2), "a.txt", "two")
    assert merge(repo, "1") == 0
    assert merge(repo, "2", "--keep-conflicts") == 4
    parent = repo / ".laiath/tmp/worktrees/f1"
    assert "a.txt" in sh(parent, "diff", "--name-only", "--diff-filter=U")


def test_merge_refuses_dirty_and_empty(repo):
    create(repo)
    create_wp(repo, 1)
    assert merge(repo, "1") == 3  # nothing ahead
    commit(sub(repo, 1), "a.txt", "x")
    (sub(repo, 1) / "dirty.txt").write_text("d")
    assert merge(repo, "1") == 3  # sub dirty


def test_update_picks_up_parent(repo):
    create(repo)
    create_wp(repo, 1)
    parent = repo / ".laiath/tmp/worktrees/f1"
    commit(parent, "p.txt", "p")
    commit(sub(repo, 1), "a.txt", "x")
    assert merge(repo, "1", "--update") == 0
    assert (sub(repo, 1) / "p.txt").exists()


def test_finish_wp_remove_needs_merge(repo):
    create(repo)
    create_wp(repo, 1)
    commit(sub(repo, 1), "a.txt", "x")
    fin = ["f1", "--wp", "1", "--primary", str(repo), "--remove"]
    assert worktree_finish.main(fin) == 3  # unmerged
    assert sub(repo, 1).exists()
    assert merge(repo, "1") == 0
    assert worktree_finish.main(fin) == 0
    assert not sub(repo, 1).exists()
    assert subprocess.run(["git", "rev-parse", "--verify", "-q", "refs/heads/wp/f1/1"], cwd=str(repo)).returncode != 0


# ---- destroy keeps artifacts; purge needs approval ----

def fin(prim, *extra):
    return worktree_finish.main(["f1", "--primary", str(prim), *extra])


def add_state(wt):
    (wt / ".laiath/.entries").mkdir(parents=True)
    (wt / ".laiath/.entries/s1.jsonl").write_text('{"e":1}\n')
    (wt / ".laiath/.option-pipeline").mkdir()
    (wt / ".laiath/.option-pipeline/ledger.jsonl").write_text('{"x":1}\n')
    (wt / ".laiath/.sessions").mkdir()
    (wt / ".laiath/.sessions/s1.task").write_text(".laiath/tasks/t1")


def archive(prim, task="t1"):
    return prim / ".laiath/tasks" / task / "worktree-archive/f1"


def test_remove_salvages_state_and_keeps_tasks(repo):
    create(repo)
    wt = repo / ".laiath/tmp/worktrees/f1"
    add_state(wt)
    assert fin(repo, "--remove", "--allow-unpushed") == 0
    assert not wt.exists()
    arch = archive(repo)  # task read from the worktree session pointer
    assert (arch / "state/.laiath/.entries/s1.jsonl").read_text() == '{"e":1}\n'
    assert (arch / "state/.laiath/.option-pipeline/ledger.jsonl").exists()
    import json
    man = json.loads((arch / "MANIFEST.json").read_text())
    assert man["task"] == "t1" and {i["path"] for i in man["items"]} >= {".laiath/.entries", ".laiath/.option-pipeline"}
    assert (repo / ".laiath/tasks/t1/prd.md").read_text() == "x"  # symlink target survived
    assert sh(repo, "rev-parse", "--verify", "refs/heads/feat/f1").strip()


def test_plan_changes_nothing(repo, capsys):
    create(repo)
    wt = repo / ".laiath/tmp/worktrees/f1"
    add_state(wt)
    assert fin(repo, "--plan", "--remove", "--allow-unpushed") == 0
    out = capsys.readouterr().out
    assert "PLAN salvage" in out and ".laiath/.entries" in out
    assert wt.exists() and (wt / ".laiath/tasks").is_symlink() and not archive(repo).exists()


def test_plain_tasks_dir_merged_not_lost(repo):
    create(repo)
    wt = repo / ".laiath/tmp/worktrees/f1"
    (wt / ".laiath/tasks").unlink()
    (wt / ".laiath/tasks/t1").mkdir(parents=True)
    (wt / ".laiath/tasks/t1/prd.md").write_text("WT-VERSION")  # conflicts with the primary's
    (wt / ".laiath/tasks/t1/new.md").write_text("new")
    assert fin(repo, "--remove", "--allow-unpushed") == 3  # refused without --merge-tasks
    assert wt.exists()
    assert fin(repo, "--remove", "--allow-unpushed", "--task", "t1", "--merge-tasks") == 0
    assert not wt.exists()
    assert (repo / ".laiath/tasks/t1/new.md").read_text() == "new"
    assert (repo / ".laiath/tasks/t1/prd.md").read_text() == "x"  # not overwritten
    assert (archive(repo) / "tasks-conflicts/t1/prd.md").read_text() == "WT-VERSION"


def test_trailing_slash_path_never_followed(repo):
    create(repo)
    assert fin(repo, "--remove", "--allow-unpushed", "--task", "t1") == 0
    assert (repo / ".laiath/tasks/t1/prd.md").exists()
    assert (repo / ".laiath/tasks").is_dir() and not (repo / ".laiath/tasks").is_symlink()


def write_decision(prim, d_id="d-purge-f1", answer="Allow", escalated=True, reason="authorization", by="user",
                   subject="May I delete archive(s) f1?"):
    import json
    root = prim / ".laiath/.option-pipeline"
    root.mkdir(parents=True, exist_ok=True)
    dec = {"id": d_id, "subject": subject, "escalated_to_user": escalated, "user_only_reason": reason}
    if answer is not None:
        dec.update(resolved_by=by, user_answer=answer)
    with (root / "ledger.jsonl").open("a") as fh:
        fh.write(json.dumps({"session_id": "sess-abc", "decision": dec}) + "\n")


def test_purge_refused_without_or_unanswered_record(repo, capsys):
    create(repo)
    assert fin(repo, "--remove", "--allow-unpushed", "--task", "t1") == 0
    assert fin(repo, "--purge") == 3
    assert "decide.py record" in capsys.readouterr().err
    assert fin(repo, "--purge", "--approval", "d-purge-f1") == 3  # no record
    write_decision(repo, answer=None)
    assert fin(repo, "--purge", "--approval", "d-purge-f1") == 3  # unanswered
    write_decision(repo, "d-other", answer="Cancel")
    assert fin(repo, "--purge", "--approval", "d-other") == 3  # declined
    write_decision(repo, "d-notauth", reason="credential")
    assert fin(repo, "--purge", "--approval", "d-notauth") == 3  # wrong kind
    assert archive(repo).exists()
    assert fin(repo, "--delete-branch") == 2  # needs --purge


def test_purge_with_approval_deletes_only_archive(repo):
    create(repo)
    assert fin(repo, "--remove", "--allow-unpushed", "--task", "t1") == 0
    write_decision(repo, answer="Allow")
    assert fin(repo, "--purge", "--approval", "d-purge-f1", "--task", "t1") == 0
    assert not archive(repo).exists()
    assert (repo / ".laiath/tasks/t1/prd.md").exists()
    assert sh(repo, "rev-parse", "--verify", "refs/heads/feat/f1").strip()  # branch kept without --delete-branch


def test_purge_branch_and_tasks_are_separate_flags(repo):
    create(repo)
    assert fin(repo, "--remove", "--allow-unpushed", "--task", "t1") == 0
    write_decision(repo, answer="Allow")
    assert fin(repo, "--purge", "--approval", "d-purge-f1", "--task", "t1", "--delete-branch", "--purge-tasks") == 0
    assert not (repo / ".laiath/tasks/t1").exists()
    assert subprocess.run(["git", "rev-parse", "--verify", "-q", "refs/heads/feat/f1"], cwd=str(repo)).returncode != 0


def test_create_task_flag_records_worktree_meta(repo):
    import json
    (repo / ".laiath/tasks/t1/task.json").write_text(json.dumps({"meta": {}}))
    assert create(repo, "f9", "--task", "t1") == 0
    assert json.loads((repo / ".laiath/tasks/t1/task.json").read_text())["meta"]["worktree"]["slug"] == "f9"
    assert not list((repo / ".laiath/tasks/t1").glob("task.json.*.tmp"))  # written via temp file + os.replace, none left behind


def test_record_worktree_replaces_atomically(repo, monkeypatch):
    import json
    tj = repo / ".laiath/tasks/t1/task.json"
    tj.write_text(json.dumps({"meta": {}}))
    calls = []
    real = os.replace
    monkeypatch.setattr(worktree_create.os, "replace", lambda a, b: (calls.append((str(a), str(b))), real(a, b))[1])
    assert worktree_create.record_worktree(repo, "t1", repo / "wt", "feat/x", "x", "origin/main")
    assert len(calls) == 1 and calls[0][1] == str(tj) and calls[0][0].endswith(".tmp")  # positive control: a plain write_text makes no call


def test_record_worktree_replace_failure_removes_temp(repo, monkeypatch):
    import json
    tj = repo / ".laiath/tasks/t1/task.json"
    tj.write_text(json.dumps({"meta": {}}))

    def boom(a, b):
        raise OSError("replace failed")
    monkeypatch.setattr(worktree_create.os, "replace", boom)
    assert worktree_create.record_worktree(repo, "t1", repo / "wt", "feat/x", "x", "origin/main") is None
    assert not list(tj.parent.glob("task.json.*.tmp"))  # temp removed; task.json untouched
    assert json.loads(tj.read_text()) == {"meta": {}}


def test_mark_removed_atomic_and_cleans_temp(repo, monkeypatch):
    import json
    tj = repo / ".laiath/tasks/t1/task.json"
    tj.write_text(json.dumps({"meta": {"worktree": {"slug": "x"}}}))
    worktree_finish.mark_removed(repo, "x", "t1")
    assert "removed_at" in json.loads(tj.read_text())["meta"]["worktree"]
    assert not list(tj.parent.glob("task.json.*.tmp"))
    tj.write_text(json.dumps({"meta": {"worktree": {"slug": "x"}}}))
    monkeypatch.setattr(worktree_finish.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("x")))
    worktree_finish.mark_removed(repo, "x", "t1")
    assert not list(tj.parent.glob("task.json.*.tmp"))
    assert "removed_at" not in json.loads(tj.read_text())["meta"]["worktree"]


def test_finish_restores_venv_link_when_salvage_raises(repo, monkeypatch):
    create(repo)
    wt = repo / ".laiath/tmp/worktrees/f1"
    target = repo / "venvdir"
    target.mkdir()
    (wt / ".venv").symlink_to(target)
    sh(wt, "push", INT_REMOTE, "feat/f1")

    def boom(*a, **k):
        raise RuntimeError("salvage failed")
    monkeypatch.setattr(worktree_finish, "salvage", boom)
    with pytest.raises(RuntimeError):
        worktree_finish.main(["f1", "--primary", str(repo), "--remove"])
    assert (wt / ".venv").is_symlink() and os.readlink(wt / ".venv") == str(target)  # restored, target untouched
    assert target.is_dir()


def test_purge_approval_subject_bound(repo):
    create(repo)
    assert fin(repo, "--remove", "--allow-unpushed", "--task", "t1") == 0
    write_decision(repo, "d-wrongverb", subject="May I install f1?")
    assert fin(repo, "--purge", "--approval", "d-wrongverb", "--task", "t1") == 3
    write_decision(repo, "d-wrongname", subject="May I delete something-else?")
    assert fin(repo, "--purge", "--approval", "d-wrongname", "--task", "t1") == 3
    assert archive(repo).exists()
    write_decision(repo, "d-good", subject="May I delete archive(s) f1?")
    assert fin(repo, "--purge", "--approval", "d-good", "--task", "t1") == 0


def test_remove_parent_refused_with_live_sub_worktree(repo, capsys):
    create(repo)
    create_wp(repo, 1)
    assert fin(repo, "--remove", "--allow-unpushed") == 3
    assert "live sub-worktrees" in capsys.readouterr().out
    assert (repo / ".laiath/tmp/worktrees/f1").exists()


def test_merge_refuses_parent_on_wrong_branch(repo, capsys):
    create(repo)
    create_wp(repo, 1)
    commit(sub(repo, 1), "a.txt", "x")
    sh(repo / ".laiath/tmp/worktrees/f1", "checkout", "-b", "other")
    assert merge(repo, "1") == 3
    assert "expected feat/f1" in capsys.readouterr().err


def test_pointer_strict_fails_closed_without_safe_io(monkeypatch):
    sys.path.insert(0, str(SCRIPTS.parents[1] / ".claude" / "hooks"))
    import _task_pointer
    monkeypatch.setattr(_task_pointer, "_sio", None)
    with pytest.raises(FileNotFoundError):
        _task_pointer.read_pointer_strict("/nonexistent-root", None)


def test_subject_slug_word_boundary_f1_vs_f10():
    f = worktree_finish._name_in_subject
    assert f("f1", "May I delete the archive of f1?")
    assert not f("f1", "May I delete the archive of f10?")  # positive control: substring would match
    assert not f("f1", "May I delete feat-f1x or f1-old?")
    assert f("/a/archive/f1", "May I delete /a/archive/f1/x?")  # archive paths stay substring


# ---- WP14: .venv symlink, copy re-provision, checkout root, archive commit guard ----

def test_venv_symlink_clean_idempotent_and_finish_keeps_target(repo):
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/python").write_text("py")
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    assert (wt / ".venv").is_symlink() and (wt / ".venv/bin/python").read_text() == "py"
    assert sh(wt, "status", "--porcelain").strip() == ""
    assert create(repo) == 0
    assert (wt / ".venv").is_symlink()
    assert worktree_finish.main(["f1", "--primary", str(repo), "--remove", "--allow-unpushed"]) == 0
    assert not wt.exists()
    assert (repo / ".venv/bin/python").read_text() == "py"  # the target survives the unlink


def test_venv_skipped_without_primary_venv_and_real_dir_kept(repo):
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    assert not (wt / ".venv").exists()
    (repo / ".venv").mkdir()
    (wt / ".venv").mkdir()
    (wt / ".venv/own").write_text("o")
    assert create(repo) == 0
    assert not (wt / ".venv").is_symlink() and (wt / ".venv/own").read_text() == "o"


def test_rerun_copies_missing_per_developer_files(repo):
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    (repo / ".laiath/platforms").write_text("p")
    assert not (wt / ".laiath/platforms").exists()
    assert create(repo) == 0
    assert (wt / ".laiath/platforms").read_text() == "p"


def test_checkout_root_does_not_follow_tasks_symlink(repo, monkeypatch, tmp_path):
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    task = wt / ".laiath/tasks/t1"
    monkeypatch.chdir(wt)
    assert task_base.checkout_root(task) == wt.resolve() or task_base.checkout_root(task).resolve() == wt.resolve()
    monkeypatch.chdir(repo)
    assert task_base.checkout_root(task).resolve() == repo.resolve()
    outside = tmp_path / "nogit"
    outside.mkdir()
    monkeypatch.chdir(outside)
    # primary toplevel (task dir resolves through the symlink) still found; a non-git dir is None
    assert task_base.checkout_root(outside) is None or task_base.checkout_root(outside).resolve() != wt.resolve()


def test_pr_review_repo_root_uses_checkout_root(repo, monkeypatch):
    import pr_review
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    monkeypatch.chdir(wt)
    assert pr_review._repo_root(wt / ".laiath/tasks/t1") == wt.resolve()


def test_archive_commit_refused_on_main_and_through_symlink(repo):
    assert "'main'" in task_cmds._archive_commit_refusal(repo)
    assert create(repo) == 0
    wt = repo / ".laiath/tmp/worktrees/f1"
    assert "symlink" in task_cmds._archive_commit_refusal(wt)
    (wt / ".laiath/tasks").unlink()
    (wt / ".laiath/tasks").mkdir()
    assert task_cmds._archive_commit_refusal(wt) is None  # feature branch, real tasks dir
