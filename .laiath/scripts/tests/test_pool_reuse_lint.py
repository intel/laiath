# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pool_reuse_lint.py (HG-011)."""
import importlib.util
import os
import sys

import pytest

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCRIPTS)
import laiath_tmp  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "pool_reuse_lint", os.path.join(SCRIPTS, "pool_reuse_lint.py"))
prl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prl)

HEADER = "| data | generic pool | API read | greenfield | outcome |\n|---|---|---|---|---|\n"
GF = "greenfield: reuse: engine builds it"
C123 = ["global KV", "block pool: lib.rs:3298", "lib.rs:3296"]


def _row(cells):
    return "| " + " | ".join(cells) + " |"


def _table(row):
    return "### Generic pool reuse\n\n" + HEADER + row + "\n"


CASES = [
    ("nt-lite", C123 + [GF, "new: capability: not lite-sized, touches 62 consumers in state.rs:100; d-x-a"],
     {"blocker-text-nontechnical"}),
    ("nt-kind-noconsumer", C123 + [GF, "skip: no-consumer: one session only (lib.rs:10); d-x-b"],
     {"blocker-kind-invalid"}),
    ("nt-contract", C123 + [GF, "new: capability: a new field is a shared-contract change (radix.rs:445); d-x-c"],
     {"blocker-text-nontechnical"}),
    ("nt-size-as-capability", C123 + [GF, "skip: capability: the generic ring costs +170 MiB (lib.rs:2373); d-x-d"],
     {"memory-unformulated"}),
    ("nt-memory-no-tunable",
     C123 + [GF, "skip: memory: formula: bytes = 2*64*4096*48 = 25165824 (lib.rs:20); d-x-e"],
     {"memory-no-tunable"}),
    ("nt-instance", ["global KV", "block pool: arch-owned instance (kv.rs:275)", "lib.rs:3296", GF,
                     "reuse: arch-owned instance of the block pool; d-x-f"],
     {"instance-not-reuse"}),
    ("nt-inherited", C123 + [GF, "skip: inherited: kept from the earlier stage (lib.rs:2940); d-x-g"],
     {"blocker-kind-invalid", "blocker-text-nontechnical"}),
    ("nt-no-greenfield", C123 + ["n/a", "skip: capability: no such layout (lib.rs:1); d-x-h"],
     {"greenfield-missing"}),
    ("nt-was-only", C123 + [GF, "skip: capability: no such layout (lib.rs:1); was d-old"],
     {"decision-missing"}),
    ("nt-shape", C123 + [GF], {"shape"}),
    ("ok-capability", C123 + ["greenfield: new: the model has no head for it",
                              "skip: capability: the model has no MTP head, so the pool holds no data (config.rs:120); d-x-i"],
     set()),
    ("ok-memory", C123 + ["greenfield: new: own per-layer rows",
                          "new: memory: formula: bytes = 48 x 8192 x 4096 x 2 = 3221225472 at max_ctx 8192 (lib.rs:2351); tunable: none; d-x-j"],
     set()),
    ("ok-correctness", C123 + ["greenfield: new: page size differs",
                               "new: correctness: the pool rounds pages to 16 and the kernel reads page 64 rows (kv.rs:10); d-x-k"],
     set()),
    ("ok-reuse-engine", C123 + ["greenfield: reuse: engine instance",
                                "reuse: engine instance built at lib.rs:3298; d-x-l"], set()),
    ("ok-user-scope", C123 + ["greenfield: reuse: shares the backing",
                              'skip: user-scope: prd.md "MTP sub-pool stays out"; d-x-m'], set()),
    ("ok-rejudged", C123 + ["greenfield: new: no head",
                            "skip: capability: no MTP head (config.rs:120); was d-old, d-new"], set()),
    ("ok-perf", C123 + ["greenfield: reuse: engine builds it",
                        "skip: perf: decode loses 18% at 410 GB/s of 456 GB/s roofline (bench.log:4); d-x-n"], set()),
    ("ok-correctness-bytes", C123 + ["greenfield: new: row pitch differs",
                                     "new: correctness: the pool pads rows to 16 bytes and the kernel reads 64 (kv.rs:10); d-x-o"],
     set()),
    ("ok-lifetime", C123 + ["greenfield: new: snapshot outlives the pool slot",
                            "skip: lifetime: the snapshot is taken at an earlier stage of the forward than the pool frees it (fwd.rs:9); d-x-p"],
     set()),
    ("ok-reuse-engine-own", C123 + ["greenfield: reuse: engine instance",
                                    "reuse: the engine's own instance at lib.rs:3298; d-x-r"], set()),
    ("ok-reuse-no-new", C123 + ["greenfield: reuse: engine instance",
                                "reuse: engine instance at lib.rs:3298, no new instance built; d-x-s"], set()),
    ("nt-perf-cost", C123 + ["greenfield: reuse: engine builds it",
                             "skip: perf: the ring costs +170 MiB per request (lib.rs:2373); d-x-u"],
     {"memory-unformulated"}),
    ("nt-earlier-decision", C123 + ["greenfield: reuse: engine builds it",
                                    "skip: capability: kept as the earlier stage's decision said (lib.rs:5); d-x-q"],
     {"blocker-text-nontechnical"}),
    ("nt-own-instance", C123 + ["greenfield: reuse: engine instance",
                                "reuse: the arch's own instance (kv.rs:275); d-x-t"], {"instance-not-reuse"}),
]


@pytest.mark.parametrize("case_id,cells,expected", CASES, ids=[c[0] for c in CASES])
def test_lint_rows(case_id, cells, expected):
    got = {code for _, code, _ in prl.lint_text(_table(_row(cells)))}
    assert got == expected


def test_no_table():
    assert prl.lint_text("# Plan\n\n## Other\n\n| a | b |\n|---|---|\n| 1 | 2 |\n") == []


def test_main_exit_codes(capsys):
    d = laiath_tmp.mkdtemp("poolreuse-")
    plan = os.path.join(d, "plan-lite.md")
    bad = dict((c[0], c[1]) for c in CASES)["nt-lite"]
    good = dict((c[0], c[1]) for c in CASES)["ok-capability"]
    with open(plan, "w", encoding="utf-8") as f:
        f.write(_table(_row(bad)))
    assert prl.main([d]) == 1
    assert "POOL-ROW plan-lite.md 1 blocker-text-nontechnical" in capsys.readouterr().out
    with open(plan, "w", encoding="utf-8") as f:
        f.write(_table(_row(good)))
    assert prl.main([d]) == 0
    assert "POOL-ROWS 1 rows, 0 flags" in capsys.readouterr().out
    assert prl.main([]) == 2
