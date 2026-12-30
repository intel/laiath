# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`epic.py validate-plan` and `feature-graph.json`: no graph = unchanged output, graph = its lint findings.
Each subprocess is a single bounded call."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "tests"))
from _test_epic import Env, make_repo  # noqa: E402
from _test_epic_stage import _epic_fixture as _base_fixture  # noqa: E402
import feature_graph  # noqa: E402


def _epic_fixture(t):
    """`make_repo` copies `.laiath/scripts` only; the graph lint also reads the schema."""
    out = _base_fixture(t)
    root = out[1]
    (root / ".laiath" / "schemas").mkdir(parents=True, exist_ok=True)
    shutil.copy(feature_graph.SCHEMA_PATH, root / ".laiath" / "schemas" / feature_graph.SCHEMA_PATH.name)
    return out

BAD_GRAPH = {"schema": "laiath.feature-graph/v1"}  # no `features`: always an error
MIN_GRAPH = {"schema": "laiath.feature-graph/v1", "features": [{"id": "ar"}]}


def _write(parent: Path, doc) -> Path:
    gp = parent / "feature-graph.json"
    gp.write_text(json.dumps(doc), encoding="utf-8")
    return gp


def test_no_graph_unchanged():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        cp = env.epic("validate-plan", prel)
        assert cp.returncode == 0 and cp.stdout.strip() == "epic validate-plan: ok", (cp.stdout, cp.stderr)
        pf.unlink()
        cp = env.epic("validate-plan", prel)
        assert cp.returncode == 1 and "not found" in cp.stderr and cp.stdout == "", (cp.stdout, cp.stderr)


def test_graph_error_fails():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        _write(parent, BAD_GRAPH)
        cp = env.epic("validate-plan", prel)
        assert cp.returncode == 1, (cp.stdout, cp.stderr)
        assert "epic validate-plan: ok" not in cp.stdout
        assert cp.stdout.strip(), "finding line expected"


def test_graph_clean_exit_as_before():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        gp = _write(parent, MIN_GRAPH)
        errors = [f for f in feature_graph.lint(gp) if f[0] == "error"]
        cp = env.epic("validate-plan", prel)
        if errors:
            assert cp.returncode == 1, (cp.stdout, cp.stderr)
        else:
            assert cp.returncode == 0 and "epic validate-plan: ok" in cp.stdout, (cp.stdout, cp.stderr)


def test_no_plan_graph_only():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        pf.unlink()
        _write(parent, BAD_GRAPH)
        cp = env.epic("validate-plan", prel)
        assert cp.returncode == 1 and "not found" not in cp.stderr, (cp.stdout, cp.stderr)
        assert cp.stdout.strip()
        gp = _write(parent, MIN_GRAPH)
        errors = [f for f in feature_graph.lint(gp) if f[0] == "error"]
        cp = env.epic("validate-plan", prel)
        assert cp.returncode == (1 if errors else 0), (cp.stdout, cp.stderr)
