# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for bash_timing_table.py with a synthetic fixture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bash_timing_table as bt  # noqa: E402

MARK = "SECRET_MARKER_XYZ"


def _local(path):
    rows = []
    for i in range(1, 101):
        rows.append({"file": "f", "agent": "runner", "tool": "Bash", "t0": 1.8e9 + i,
                     "dur": float(i), "cmd": f"cargo build --{MARK}", "bg": False, "bgid": None})
    rows.append({"file": "f", "agent": "main", "tool": "Bash", "t0": 1.8e9, "dur": -3,
                 "cmd": "ls", "bg": False, "bgid": None})
    rows.append({"file": "f", "agent": "main", "tool": "Bash", "t0": 1.8e9, "dur": 9999,
                 "cmd": "ls", "bg": False, "bgid": None})
    rows.append({"file": "f", "agent": "main", "tool": "Bash", "t0": 1.8e9, "dur": 1,
                 "cmd": "ls", "bg": True, "bgid": "x"})
    rows.append({"file": "f", "agent": "main", "tool": "Read", "t0": 1.8e9, "dur": 1,
                 "cmd": "", "bg": False, "bgid": None})
    rows.append({"file": "f", "agent": "main", "tool": "Bash", "t0": 1.8e9, "dur": 2,
                 "cmd": "cd /x && FOO=1 python3 .laiath/scripts/validation_status.py wait t",
                 "bg": False, "bgid": None})
    path.write_text(json.dumps(rows))


def _otel(path):
    rows = [{"ts": int(1.8e18), "name": "tool_result", "attrs": {
        "tool_name": "Bash", "duration_ms": 2000,
        "tool_parameters": json.dumps({"command": f"git status {MARK}"}),
        "user.name": MARK}},
        {"ts": int(1.8e18), "name": "tool_result", "attrs": {
            "tool_name": "Bash", "duration_ms": 1000, "tool_parameters": "{}"}},
        {"ts": int(1.8e18), "name": "tool_result", "attrs": {
            "tool_name": "Read", "duration_ms": 1000}}]
    path.write_text(json.dumps(rows))


def test_classify_and_prefix_strip():
    assert bt.classify("cd /a && FOO=1 python3 x/validation_status.py wait t") == "validation-wait"
    assert bt.classify("python3 validation_status.py run t --tier tier0") == "validation-run"
    assert bt.classify("git grep -n foo") == "readonly"
    assert bt.classify("git status") == "git"
    assert bt.classify("python3 foo.py") == "python-script"
    assert bt.classify("") == "other"


def test_percentiles_nearest_rank():
    v = list(range(1, 101))
    assert bt.pct(v, 50) == 50
    assert bt.pct(v, 90) == 90
    assert bt.pct(v, 99) == 99
    assert bt.pct([5], 99) == 5


def test_aggregate_trim_and_no_leak(tmp_path, capsys):
    lp, op = tmp_path / "l.json", tmp_path / "o.json"
    _local(lp)
    _otel(op)
    assert bt.main(["--local", str(lp), "--otel", str(op)]) == 0
    out = capsys.readouterr().out
    assert MARK not in out
    assert "trimmed 2" in out and "background excluded 1" in out
    assert "| cargo | 100 | 50.0 | 90.0 | 99.0 | 100.0 | 0.0% | 0.0% |" in out
    assert "n<30" in out  # runner/main small cells
    assert "fleet rows 2" in out


def test_doc_block_idempotent(tmp_path):
    lp, op = tmp_path / "l.json", tmp_path / "o.json"
    _local(lp)
    _otel(op)
    doc = tmp_path / "d.md"
    doc.write_text(f"head\n{bt.BEGIN}\nold\n{bt.END}\ntail\n")
    args = ["--local", str(lp), "--otel", str(op), "--write-doc", str(doc)]
    bt.main(args)
    first = doc.read_bytes()
    bt.main(args)
    assert doc.read_bytes() == first
    t = doc.read_text()
    assert t.startswith("head\n") and t.endswith("tail\n") and "old" not in t
