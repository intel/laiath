# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr_run_env: apply never overwrites, only pr-review tasks, PATH once, schema check, run-confirm rule.

No spawns, no loops beyond fixed lists.
"""
import json
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import pr_run_env  # noqa: E402

HEAD = "a" * 40


def _task(tmp_path, ttype="pr-review", env=None, schema="laiath.pr-run-env/v1"):
    (tmp_path / "task.json").write_text(json.dumps({"meta": {"task_type": ttype}}), encoding="utf-8")
    if env is not None:
        rec = dict(env)
        rec["schema"] = schema
        (tmp_path / pr_run_env.FILE).write_text(json.dumps(rec), encoding="utf-8")
    return tmp_path


def test_explicit_env_wins(tmp_path):
    t = _task(tmp_path, env={"env": {"FOO": "rec", "BAR": "rec"}})
    environ = {"FOO": "mine", "PATH": ""}
    keys = pr_run_env.apply(t, environ)
    assert keys == ["BAR"]
    assert environ["FOO"] == "mine" and environ["BAR"] == "rec"


def test_non_pr_review_untouched(tmp_path):
    t = _task(tmp_path, ttype="general", env={"env": {"FOO": "rec"}, "path_prepend": ["/x"]})
    environ = {"PATH": "/a"}
    assert pr_run_env.apply(t, environ) == []
    assert environ == {"PATH": "/a"}


def test_path_prepend_once(tmp_path):
    t = _task(tmp_path, env={"path_prepend": ["/new", "/a"]})
    environ = {"PATH": os.pathsep.join(["/a", "/b"])}
    pr_run_env.apply(t, environ)
    pr_run_env.apply(t, environ)
    parts = environ["PATH"].split(os.pathsep)
    assert parts == ["/new", "/a", "/b"]


def test_bad_schema_ignored(tmp_path):
    t = _task(tmp_path, env={"env": {"FOO": "rec"}}, schema="other/v9")
    environ = {"PATH": "/a"}
    assert pr_run_env.load(t) is None
    assert pr_run_env.apply(t, environ) == []
    assert "FOO" not in environ


def _confirm(t, answer, head):
    (t / pr_run_env.CONFIRM_FILE).write_text(json.dumps(
        {"schema": "laiath.pr-run-confirm/v1", "answer": answer, "quote": "q", "source": "ask",
         "head_sha": head, "ts": "t"}), encoding="utf-8")


def test_run_confirmed_rule(tmp_path):
    t = _task(tmp_path)
    (t / "pr-intake.json").write_text(json.dumps({"head_sha": HEAD}), encoding="utf-8")
    ok, why = pr_run_env.run_confirmed(t)
    assert not ok and why == "no pr-run-confirm.json"
    _confirm(t, "decline", HEAD)
    ok, why = pr_run_env.run_confirmed(t)
    assert not ok and why == "declined"
    _confirm(t, "confirm", "b" * 40)
    ok, why = pr_run_env.run_confirmed(t)
    assert not ok and why == "confirm is for head " + "b" * 12
    _confirm(t, "confirm", HEAD)
    assert pr_run_env.run_confirmed(t) == (True, "")
