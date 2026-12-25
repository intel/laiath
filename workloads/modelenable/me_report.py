#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-tier report writer: one JSON file per tier under the run's output directory.

Fields: tier, verdict (PASS|FAIL|NOT_RUN), model, gguf_sha256, commit, reference_level (full|reduced|none; 2b-2
only, else n/a), samples_used, metrics, thresholds [{name, value, source}], samples [{prompt_id, text}, at least 2 on PASS],
failures [{prompt_id, position, layer, reason}, at least 1 on FAIL].
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

FILES = {"2a": "me_2a.json", "2b1": "me_2b1.json", "2b2": "me_2b2.json", "2c": "me_2c.json", "row5": "me_row5.json"}
VERDICTS = ("PASS", "FAIL", "NOT_RUN")
REPO = Path(__file__).resolve().parents[2]


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()


def write(out_dir, tier, verdict, **fields):
    """Write the tier's report; return its `ME_<TIER> <verdict>` line."""
    if tier not in FILES or verdict not in VERDICTS:
        raise ValueError(f"unknown tier {tier!r} or verdict {verdict!r}")
    if verdict == "PASS" and len(fields.get("samples", [])) < 2:
        raise ValueError(f"tier {tier}: a PASS report needs at least 2 samples of generated text")
    if verdict == "FAIL" and not fields.get("failures"):
        raise ValueError(f"tier {tier}: a FAIL report needs at least one failure")
    report = {"tier": tier, "verdict": verdict, "model": "", "gguf_sha256": "", "commit": git_commit(),
              "reference_level": "n/a", "samples_used": 0, "metrics": {}, "thresholds": [], "samples": [],
              "failures": []}
    report.update(fields)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / FILES[tier]).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return f"ME_{tier.upper()} {verdict}"
