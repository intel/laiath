# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for archive_run.py (copy-only archive of one run's task folder, option-pipeline state, claim ledger and telemetry)."""
from __future__ import annotations

import hashlib
import io
import os
import sys
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import archive_run  # noqa: E402

TASK = "05-01-demo-task"


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = archive_run.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def make_repo(root: Path, parts=("task", "pipeline", "claim", "telemetry")):
    """A fake repository root with the four sources of one run; returns {relpath: bytes}."""
    files = {}
    if "task" in parts:
        files[f".laiath/tasks/{TASK}/prd.md"] = b"prd text\n"
        files[f".laiath/tasks/{TASK}/wp/WP1.md"] = b"brief\n"
    if "pipeline" in parts:
        files[".laiath/.option-pipeline/events.jsonl"] = b'{"a":1}\n' * 3
        files[".laiath/.option-pipeline/ledger.jsonl"] = b'{"b":2}\n'
    if "claim" in parts:
        files[".laiath/.claim-ledger/s1.jsonl"] = b'{"c":3}\n' * 2
    if "telemetry" in parts:
        files[".laiath/telemetry/events.ndjson"] = b'{"event_name":"claim.declared"}\n'
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return files


def digest(root: Path):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def test_copies_all_four_sources_in_audit_layout(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "out" / "run1"
    repo.mkdir()
    files = make_repo(repo)
    rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])
    assert rc == 0, (out, err)
    for rel, data in files.items():
        assert (dest / rel).read_bytes() == data, rel
    # the layout that option_pipeline_audit.py --run reads: <run>/.laiath/.option-pipeline
    assert (dest / ".laiath" / ".option-pipeline" / "events.jsonl").is_file()


def test_prints_byte_size_of_each_source_before_copying(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    files = make_repo(repo)
    rc, out, _ = run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])
    assert rc == 0
    pipeline = sum(len(d) for r, d in files.items() if ".option-pipeline" in r)
    assert f".laiath/.option-pipeline: {pipeline} bytes" in out
    task = sum(len(d) for r, d in files.items() if f"tasks/{TASK}" in r)
    assert f".laiath/tasks/{TASK}: {task} bytes" in out
    assert out.count(" bytes") == 4
    assert out.rindex(" bytes") < out.index("copied ")  # every size line comes before the first copy line


def test_sources_are_never_changed_or_removed(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    make_repo(repo)
    before = digest(repo)
    assert run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])[0] == 0
    assert digest(repo) == before


def test_refuses_existing_non_empty_destination(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    make_repo(repo)
    dest.mkdir()
    (dest / "keep.txt").write_text("mine", encoding="utf-8")
    rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])
    assert rc == 3, (out, err)
    assert [p.name for p in dest.iterdir()] == ["keep.txt"]  # nothing copied into it
    assert (dest / "keep.txt").read_text(encoding="utf-8") == "mine"


def test_accepts_existing_empty_destination(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    make_repo(repo)
    dest.mkdir()
    assert run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])[0] == 0
    assert (dest / ".laiath" / "telemetry" / "events.ndjson").is_file()


def test_missing_source_is_reported_and_skipped(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    make_repo(repo, parts=("task", "telemetry"))  # no option-pipeline, no claim ledger
    rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])
    assert rc == 0, (out, err)
    lines = out.splitlines()
    assert "source .laiath/.option-pipeline: missing (skipped)" in lines
    assert "source .laiath/.claim-ledger: missing (skipped)" in lines
    assert (dest / ".laiath" / "telemetry" / "events.ndjson").is_file()
    assert not (dest / ".laiath" / ".option-pipeline").exists()


def test_nothing_to_copy_exits_4_and_leaves_no_destination(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])
    assert rc == 4, (out, err)
    assert not dest.exists()


def test_bad_task_name_is_a_usage_error(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    make_repo(repo)
    for bad in ("../x", "a/b", "", ".."):
        rc, _, _ = run(["--root", str(repo), "--task", bad, "--dest", str(tmp_path / "d")])
        assert rc == 2, bad
    assert not (tmp_path / "d").exists()


def test_destination_inside_a_source_is_refused(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    make_repo(repo)
    before = digest(repo)
    rc, _, _ = run(["--root", str(repo), "--task", TASK, "--dest", str(repo / ".laiath" / "telemetry" / "copy")])
    assert rc == 3
    assert digest(repo) == before


def test_top_level_symlink_source_is_copied_as_a_link_never_followed(tmp_path):
    repo, dest, outside = tmp_path / "repo", tmp_path / "run", tmp_path / "outside"
    repo.mkdir()
    make_repo(repo, parts=("task", "pipeline", "claim"))
    outside.mkdir()
    (outside / "secret.txt").write_text("not part of the run", encoding="utf-8")
    (outside / "sub").mkdir()
    (outside / "sub" / "deep.txt").write_text("also outside", encoding="utf-8")
    (repo / ".laiath" / "telemetry").symlink_to(outside, target_is_directory=True)
    before = digest(repo)
    rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])
    assert rc == 0, (out, err)
    link = dest / ".laiath" / "telemetry"
    # The copy keeps the source link's target verbatim and it names `outside`. Windows os.readlink returns the
    # substitute name (`\\?\C:\...`), not the string passed to symlink_to, so compare against the source link
    # and check the target is the same directory instead of comparing with str(outside).
    target = os.readlink(link)
    assert link.is_symlink() and target == os.readlink(repo / ".laiath" / "telemetry")
    assert os.path.samefile(target, outside)
    copied = {n for _b, _d, names in os.walk(dest, followlinks=False) for n in names}
    assert "secret.txt" not in copied and "deep.txt" not in copied  # nothing from outside the tree was copied
    assert digest(repo) == before and sorted(p.name for p in outside.iterdir()) == ["secret.txt", "sub"]
    assert f".laiath/telemetry: {os.lstat(repo / '.laiath' / 'telemetry').st_size} bytes" in out  # sized as a link


@contextmanager
def _byte_range_lock(path: Path, size: int):
    import msvcrt

    with open(path, "r+b") as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, size)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, size)


def _make_uncopyable(path: Path):
    """Create a file in the source tree that the OS refuses to copy; returns the context to hold during the copy.

    POSIX: a FIFO (a special file: shutil raises SpecialFileError). Windows has no os.mkfifo: a regular file
    under a mandatory byte-range lock held by this process (the copy's read fails with WinError 33).
    Both make the real shutil copy raise an OSError; nothing in archive_run is patched.
    """
    if hasattr(os, "mkfifo"):
        os.mkfifo(path)
        return nullcontext()
    path.write_bytes(b"locked\n")
    return _byte_range_lock(path, 7)


def test_copy_failure_exit_5_keeps_sources_unchanged(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    make_repo(repo)
    blocker = _make_uncopyable(repo / ".laiath" / ".claim-ledger" / "pipe")
    before = digest(repo)  # taken before the Windows lock is held (digest reads every regular file)
    with blocker:
        rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest)])
    assert rc == 5, (out, err)
    assert "copy failed" in err
    assert (dest / ".laiath" / ".option-pipeline" / "events.jsonl").is_file()  # the part copied before the failure stays
    assert not (dest / ".laiath" / "telemetry").exists()  # the source after the failing one was not reached
    assert digest(repo) == before and (repo / ".laiath" / ".claim-ledger" / "pipe").exists()


def test_usage_text_documents_exit_codes(capsys):
    with pytest.raises(SystemExit) as se:
        archive_run.main(["--help"])
    assert se.value.code == 0
    text = capsys.readouterr().out
    for code in ("0", "2", "3", "4", "5"):
        assert f"  {code}  " in text, code
    assert "copy" in text.lower() and "never" in text.lower()


PLANTED = "sudo password is " + "hunter2example"


def test_scan_flags_a_planted_credential_and_exits_6_without_printing_it(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    make_repo(repo)
    (repo / ".laiath" / "tasks" / TASK / "notes.md").write_text("line one\n" + PLANTED + "\n", encoding="utf-8")
    rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest), "--scan"])
    assert rc == 6, (out, err)
    assert f".laiath/tasks/{TASK}/notes.md:2" in out
    assert "hunter2example" not in out + err
    assert (dest / ".laiath" / "tasks" / TASK / "notes.md").is_file()  # the archive is still written


def test_scan_of_a_clean_archive_exits_0(tmp_path):
    repo, dest = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    make_repo(repo)
    rc, out, err = run(["--root", str(repo), "--task", TASK, "--dest", str(dest), "--scan"])
    assert rc == 0, (out, err)
    assert "secret-scan: 0 finding(s)" in out


def test_scan_alone_checks_an_existing_folder(tmp_path):
    folder = tmp_path / "collected"
    (folder / "transcripts").mkdir(parents=True)
    (folder / "transcripts" / "main.jsonl").write_text('{"x": "' + PLANTED + '"}\n', encoding="utf-8")
    rc, out, err = run(["--dest", str(folder), "--scan"])
    assert rc == 6, (out, err)
    assert "transcripts/main.jsonl:1" in out and "hunter2example" not in out + err
    rc, _, _ = run(["--dest", str(tmp_path / "missing"), "--scan"])
    assert rc == 2
