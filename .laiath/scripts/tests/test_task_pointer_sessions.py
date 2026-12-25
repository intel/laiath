# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-session current-task pointers: isolation between concurrent sessions (scripts side)."""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, SCRIPTS_DIR)
from common import paths  # noqa: E402
import task_cmds  # noqa: E402

_SID_VARS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")


def _root():
    base = Path(__file__).resolve().parents[3] / ".laiath" / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=base))
    (root / ".laiath" / "tasks").mkdir(parents=True)
    (root / ".git").mkdir()
    for name in ("t-a", "t-b"):
        d = root / ".laiath" / "tasks" / name
        d.mkdir()
        (d / "task.json").write_text(json.dumps({"name": name, "status": "in_progress"}), encoding="utf-8")
    return root


def _env(sid):
    for v in _SID_VARS:
        os.environ.pop(v, None)
    if sid:
        os.environ["LAIATH_SESSION_ID"] = sid


def check(cond, msg):
    if not cond:
        print("FAIL: " + msg)
        sys.exit(1)


def main():
    root = _root()
    A, B = ".laiath/tasks/t-a", ".laiath/tasks/t-b"
    try:
        _env("sess-A")
        check(paths.set_current_task(A, root), "A start")
        _env("sess-B")
        check(paths.get_current_task(root) is None, "B sees no task before its own start")
        check(paths.set_current_task(B, root), "B start")
        check(paths.get_current_task(root) == B, "B resolves own task")
        _env("sess-A")
        check(paths.get_current_task(root) == A, "B start must not change A")
        check(paths.get_current_task(root, session="sess-B") == B, "explicit session arg")

        # create guard: A's open task does not block B's create
        _env("sess-C")
        args = types.SimpleNamespace(parent=None, force=False, slug="x")
        check(paths.get_current_task(root) is None, "C has no pointer")
        _env("sess-B")
        check(paths.get_current_task(root) == B, "B pointer intact")

        # known sid without session file -> None even when legacy file exists
        (root / ".laiath" / ".current-task").write_text(A, encoding="utf-8")
        _env("sess-NEW")
        check(paths.get_current_task(root) is None, "sid without file must not inherit legacy")
        # no sid -> legacy
        _env(None)
        check(paths.get_current_task(root) == A, "no sid uses legacy")
        check(paths.set_current_task(B, root), "legacy write")
        check(paths.get_current_task(root) == B, "legacy write read back")

        # clear own only
        _env("sess-A")
        check(paths.clear_current_task(root), "clear A")
        check(paths.get_current_task(root) is None, "A cleared")
        check(paths.get_current_task(root, session="sess-B") == B, "B survives A clear")

        # archive clears every pointer naming the task
        paths.set_current_task(A, root, session="sess-A")
        paths.set_current_task(A, root, session="sess-D")
        paths.clear_pointers_to(A, root)
        for s in ("sess-A", "sess-D"):
            check(paths.get_current_task(root, session=s) is None, "pointer to archived task removed " + s)
        check(paths.get_current_task(root, session="sess-B") == B, "unrelated pointer kept")
        check(paths.get_current_task(root, session=None) in (None, B), "legacy semantics")

        # sweep
        f = root / ".laiath" / ".sessions" / "sess-B.task"
        os.utime(f, (1, 1))
        check(paths.sweep_stale_sessions(root, 7) == 1 and not f.exists(), "stale sweep")
        for d in (".audit-loop-state", ".ralph-state"):          # per-sid loop state is swept too
            (root / ".laiath" / d).mkdir()
            old, new = root / ".laiath" / d / "old.json", root / ".laiath" / d / "new.json"
            old.write_text("{}", encoding="utf-8")
            new.write_text("{}", encoding="utf-8")
            os.utime(old, (1, 1))
        check(paths.sweep_stale_sessions(root, 7) == 2, "loop-state sweep count")
        check(not (root / ".laiath" / ".audit-loop-state" / "old.json").exists()
              and (root / ".laiath" / ".ralph-state" / "new.json").exists(), "loop-state sweep keeps fresh")
        # conflicting env ids -> unknown
        for v in _SID_VARS:
            os.environ.pop(v, None)
        os.environ["CLAUDE_SESSION_ID"] = "x"
        os.environ["LAIATH_SESSION_ID"] = "y"
        check(paths.session_id() is None, "conflicting ids -> None")
        _env(None)
        check(args is not None and task_cmds is not None, "imports")
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)
    print("OK")


def test_task_pointer_sessions():
    main()


if __name__ == "__main__":
    main()
