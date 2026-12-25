# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V21: capability-gate rule paragraphs (plan.md section 19.2 C-CAPDOCS, 8 rows).

Same model as test_stage_gap_rules.py: a rule paragraph is the lines from its label
line to the next blank line; `test_cap_rule` asserts every required literal is in it,
`test_cap_rule_class_only` that no forbidden token is. Doc text only: no network, no
subprocess.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_gap_rules import _paragraphs  # noqa: E402

PLAN = ".claude/agents/plan.md"
VT = ".claude/commands/laiath/validation-testset.md"
IMPL = ".claude/agents/implement.md"
DEBUG = ".claude/agents/debug.md"
SCOPE = ".claude/agents/scope.md"
REDTEAM = ".claude/agents/red-team.md"
CHECK = ".claude/agents/check.md"
SKILL = "skills/pipeline/remote-build-test.md"
PLAN_LITE = ".claude/agents/plan-lite.md"
OPTREV = ".claude/agents/option-reviewer.md"

# D73: class-level text only (no test, ISA, crate, box or issue naming).
FORBIDDEN = [
    "cpu_expert", "CPU_EXPERT", "AVX", "avx", "B70", "<ip-13>", "usr@",
    "RA-12", "1660", "test_markers",
]
POOL_FORBIDDEN = FORBIDDEN + ["inkling", "Inkling", "kv.rs", "HG-035", "#369"]

# (id, file, kind, arg, arg2, required literals, forbidden tokens)
ROWS = [
    ("plan-capgate", PLAN, "contains", "**Capability gates.**", None,
     ["gate:", "file:line", "machine fact", "before its first run", "ULT row",
      "ra check", "probe", "fact: none", "remote_test.py",
      "skills/pipeline/remote-build-test.md", "--nocapture", "SKIP:"], FORBIDDEN),
    ("vt-gatefield", VT, "contains", "**Capability gate (gate:).**", None,
     ["at:", "needs:", "fact:", "skip:", "env-skipped", "gate-record",
      "skip-unobservable", "--nocapture", "TESTSET-WRONG", "ENV-SKIPPED"], FORBIDDEN),
    ("impl-skipcheck", IMPL, "contains", "**Build+ULT stage.**", None,
     ["skipcheck", "env-skipped", "LINT-TESTSET", "not PASS", "skip-unobservable"],
     FORBIDDEN),
    ("debug-envskip", DEBUG, "contains", "**Env-skipped case.**", None,
     ["env-skipped", "SKIP-REASON", "TESTSET-WRONG", "gate", "same box"], FORBIDDEN),
    ("scope-exec", SCOPE, "start", "0. **Machine facts.**", None,
     ["--exec", "local_host", "cpu_flags"], FORBIDDEN),
    ("redteam-gate", REDTEAM, "contains", "**Capability gates.**", None,
     ["gate:", "machine fact", "placement", "DEMAND assumption"], FORBIDDEN),
    ("check-gate", CHECK, "contains", "**Capability gates.**", None,
     ["gate:", "placement", "env-skipped"], FORBIDDEN),
    ("recipe-skill", SKILL, "contains", "## Recipe", None,
     ["remote_test.py", "side file", "offline", "--image", "cache", "--dry-run"],
     FORBIDDEN),
    ("plan-poolreuse", PLAN, "contains", "**Generic pool reuse (any task type).**", None,
     ["SharedKvBacking", "gdn_state_pool", "swa_snapshot.rs", "keeps skipped", "duplicates", "## In-repo precedents",
      "### Generic pool reuse", "greenfield:", "engine-owned instance", "formula:", "tunable:", "user-scope",
      "Not a blocker:", "lite limit", "no consumer today", "an inherited decision", "tunable default",
      "file:line", "decide.py record", "d-<id>", "was d-<id>", "inherited", "No outcome is preferred",
      "pool_reuse_lint.py", "[precedent]", "Generic pool check",
      "A reuse or extend row has no kind and no blocker"], POOL_FORBIDDEN),
    ("lite-poolreuse", PLAN_LITE, "contains", "Generic pool reuse (a lite task", None,
     [".claude/agents/plan.md", "*Generic pool reuse*", "## In-repo precedents", "[precedent]", "duplicates",
      "LITE-CHECK limits size the task, never a pool outcome"], POOL_FORBIDDEN),
    ("rt-poolcheck", REDTEAM, "contains", "**Generic pool check.**", None,
     ["keeps skipped", "In-repo precedents", "*Generic pool reuse*", "file:line", "decide.py",
      "pool_reuse_lint.py", "engine-owned instance", "technical kind", "judged again",
      "DEMAND assumption HIGH", "OK assumption | generic pools", "Do not demand reuse",
      "on each `new` or skip row", "nor a blocker on a reuse or extend row"], POOL_FORBIDDEN),
    ("plan-daprecedent", PLAN, "contains", "tagged `[precedent]`", None,
     ["ME or FE task", "*Generic pool reuse* row", "the blocker it cites holds", "engine-owned instance",
      "technical kind", "does not count toward the cap"], POOL_FORBIDDEN),
    ("check-poolblocker", CHECK, "contains", "5. Design-alignment (there is no separate plan audit)", None,
     ["*Generic pool reuse*", "engine-owned instance", "precedent-blocker-invalid", "pool_reuse_lint.py"], POOL_FORBIDDEN),
    ("optrev-poolblocker", OPTREV, "contains", "**Pool blockers.**", None,
     ["*Generic pool reuse*", ".claude/agents/plan.md", "not a blocker", "file:line",
      "not evidence for or against any candidate in any direction", "reuses an engine pool"], POOL_FORBIDDEN),
]
ROW_IDS = [r[0] for r in ROWS]
ROW_BY_ID = {r[0]: r for r in ROWS}


@pytest.mark.parametrize("row_id", ROW_IDS)
def test_cap_rule(row_id):
    row = ROW_BY_ID[row_id]
    paras = _paragraphs(row)
    assert paras, f"{row_id}: labelled paragraph not found in {row[1]}"
    for para in paras:
        missing = [lit for lit in row[5] if lit not in para]
        assert not missing, f"{row_id}: missing literals {missing} in:\n{para}"


@pytest.mark.parametrize("row_id", ROW_IDS)
def test_cap_rule_class_only(row_id):
    row = ROW_BY_ID[row_id]
    paras = _paragraphs(row)
    assert paras, f"{row_id}: labelled paragraph not found in {row[1]}"
    for para in paras:
        hit = [tok for tok in row[6] if tok in para]
        assert not hit, f"{row_id}: forbidden tokens {hit} in:\n{para}"
