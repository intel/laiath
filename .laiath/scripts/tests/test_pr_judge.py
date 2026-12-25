# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pr_judge.py (plan.md 2.2): ids, question line, V1-V4, guards. Temp decide root built with the library's own writers."""
import copy
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))
import decide  # noqa: E402
import pr_judge  # noqa: E402

LIB = decide.load_lib()
HEAD = "0123456789abcdef0123"
SID = "sess-prjudge-test"


def _record(pr_id, chosen="unrelated", tier="T1"):
    dirs = ["general"] if tier == "T1" else ["feasibility", "reversibility-blast", "intent-scope"]
    rec = {
        "v": 1, "record_id": pr_id, "session_id": SID, "tier": tier,
        "scout": {"agent_id": "scout-" + pr_id,
                  "candidates": [{"id": chosen, "summary": "the chosen option", "reversibility": "R0"},
                                 {"id": "fail-unproven", "summary": "the other option", "reversibility": "R0"}]},
        "reviews": [{"direction": d, "agent_id": "rev%d-%s" % (i, pr_id), "risk": "low", "evidence_for": ["x.py:1"],
                     "evidence_against": [], "verdict": "support"} for i, d in enumerate(dirs)],
        "synthesis": {"chosen": chosen, "why_operable_now": "small and reversible change",
                      "overturn_evidence": ["a run on the path fails"], "cheapest_next_check": "run the item"},
        "safe_fallback": "fail-unproven",
    }
    return rec


def _write(root, d_id, pr_id, chosen="unrelated", tier="T1", rec=None, ledger=True, record=True, runs=True, ref=None):
    import json
    rec = rec or _record(pr_id, chosen, tier)
    if record:
        os.makedirs(os.path.join(root, "records"), exist_ok=True)
        with open(os.path.join(root, "records", "nolineage__%s.json" % pr_id), "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
    if runs:
        LIB.append_run(root, SID, rec["scout"]["agent_id"], "option-scout", "scout run")
        for r in rec["reviews"]:
            LIB.append_run(root, SID, r["agent_id"], "option-reviewer", "reviewer run")
    if ledger:
        LIB.append_ledger(root, SID, "lin", {"id": d_id, "chosen": chosen, "pipeline_ref": ref or pr_id,
                                              "tier": {"level": tier}})


@pytest.fixture
def root(tmp_path):
    r = tmp_path / ".option-pipeline"
    r.mkdir()
    return str(r)


def _ids(item="Gemma4:ar"):
    return pr_judge.ids(HEAD, item)


def test_ids_regex_and_decide_norm():
    d, p = _ids("Qwen35Dense:cb_spec")
    assert d == "d-prj-01234567-qwen35dense-cb-spec" and p == "pr-prj-01234567-qwen35dense-cb-spec"
    assert re.match(r"^pr-[a-z0-9][a-z0-9-]{2,63}$", p)
    assert decide._norm_decision_id(d) == d


def test_ids_long_key_cut_and_distinct():
    a = "feature:" + "x" * 80 + "-a"
    b = "feature:" + "x" * 80 + "-b"
    da, pa = pr_judge.ids(HEAD, a)
    db, pb = pr_judge.ids(HEAD, b)
    assert re.match(r"^pr-[a-z0-9][a-z0-9-]{2,63}$", pa)
    assert pa != pb and da != db
    assert pr_judge.ids(HEAD, a) == (da, pa)


def test_question_line_fields_and_evidence_cut():
    item = {"key": "Gemma4:ar", "cls": "shared", "status": "UNRUN", "unrun_reason": "model-unavailable",
            "evidence": ["a.rs:%d" % i for i in range(15)], "finding_locs": ["b.rs:3"], "same_file_items": ["Q:ar PASS"]}
    line = pr_judge.question_line({"number": 181}, HEAD, item)
    d, p = _ids("Gemma4:ar")
    assert line.startswith("JUDGE %s %s Gemma4:ar class=shared allowed=unrelated|static-accept|fail-unproven | PR #181 head %s" % (d, p, HEAD[:12]))
    assert "a.rs:9" in line and "a.rs:10" not in line
    assert "b.rs:3" in line and "Q:ar PASS" in line and "model-unavailable" in line
    direct = pr_judge.question_line({"number": 1}, HEAD, dict(item, cls="direct", evidence=[], finding_locs=[], same_file_items=[]))
    assert "allowed=static-accept|fail-unproven" in direct and "Findings at these files: none" in direct


def test_verify_valid(root):
    d, p = _ids()
    _write(root, d, p, "unrelated")
    v = pr_judge.verify(root, d, p, "shared", lib=LIB)
    assert v["valid"] is True and v["chosen"] == "unrelated" and v["tier"] == "T1"
    assert v["scout"] == "scout-" + p and len(v["reviewers"]) == 1


def test_v1_ledger_missing(root):
    d, p = _ids()
    _write(root, d, p, ledger=False)
    assert pr_judge.verify(root, d, p, "shared", lib=LIB)["why"] == "ledger-missing"


def test_v1_alt_not_allowed(root):
    d, p = _ids()
    _write(root, d, p, "unrelated")
    v = pr_judge.verify(root, d, p, "direct", lib=LIB)
    assert v["valid"] is False and v["why"] == "alt-not-allowed"


def test_v1_ref_mismatch(root):
    d, p = _ids()
    _write(root, d, p, ref="pr-prj-other-ref")
    assert pr_judge.verify(root, d, p, "shared", lib=LIB)["why"] == "ref-mismatch"


def test_v2_record_missing(root):
    d, p = _ids()
    _write(root, d, p, record=False)
    assert pr_judge.verify(root, d, p, "shared", lib=LIB)["why"] == "record-missing"


def test_v2_record_schema(root):
    d, p = _ids()
    rec = _record(p)
    del rec["synthesis"]
    _write(root, d, p, rec=rec)
    assert pr_judge.verify(root, d, p, "shared", lib=LIB)["why"] == "record-schema"


def test_v2_record_consistency(root):
    d, p = _ids()
    rec = _record(p, "static-accept")
    rec["synthesis"]["chosen"] = "fail-unproven"
    _write(root, d, p, "static-accept", rec=rec)
    assert pr_judge.verify(root, d, p, "shared", lib=LIB)["why"] == "record-consistency"


def test_v3_provenance(root):
    d, p = _ids()
    _write(root, d, p, runs=False)
    assert pr_judge.verify(root, d, p, "shared", lib=LIB)["why"].startswith("provenance:")


def test_v4_tier(root):
    d, p = _ids()
    rec = _record(p)
    rec["tier"] = "T0"
    _write(root, d, p, rec=rec)
    v = pr_judge.verify(root, d, p, "shared", lib=LIB)
    # check_record refuses a T0 record before V4 is reached, so the exact reason is record-schema (V4 is defence in depth)
    assert v["valid"] is False and v["why"] == "record-schema"


def test_not_able_to_decide(root):
    d, p = _ids()
    rec = _record(p)
    rec["synthesis"]["not_able_to_decide"] = True
    _write(root, d, p, rec=rec)
    v = pr_judge.verify(root, d, p, "shared", lib=LIB)
    assert v["valid"] is False and v["why"] == "not-able-to-decide"


def test_latest_ledger_row_wins(root):
    d, p = _ids()
    _write(root, d, p, "unrelated")
    LIB.append_ledger(root, SID, "lin", {"id": d, "chosen": "bogus", "pipeline_ref": p, "tier": {"level": "T1"}})
    assert pr_judge.verify(root, d, p, "shared", lib=LIB)["why"] == "alt-not-allowed"


def _valid(chosen):
    return {"valid": True, "chosen": chosen, "why": "ok"}


def test_guard_g1_unrelated_on_direct():
    r = pr_judge.apply_guards(_valid("unrelated"), "direct", set(), set(), False)
    assert r == {"effective": "fail-unproven", "overridden": "G1"}


def test_guard_g2_by_finding_and_rtr():
    r = pr_judge.apply_guards(_valid("static-accept"), "direct", {"a.rs"}, {"a.rs"}, False)
    assert r == {"effective": "fail-unproven", "overridden": "G2"}
    r = pr_judge.apply_guards(_valid("static-accept"), "shared", {"a.rs"}, set(), True)
    assert r["overridden"] == "G2"
    r = pr_judge.apply_guards(_valid("static-accept"), "shared", {"a.rs"}, {"other.rs"}, False)
    assert r == {"effective": "static-accept", "overridden": None}


def test_guard_pass_through_and_default():
    assert pr_judge.apply_guards(_valid("unrelated"), "shared", set(), set(), False) == {"effective": "unrelated", "overridden": None}
    r = pr_judge.apply_guards(None, "shared", set(), set(), False)
    assert r["effective"] == "fail-unproven" and r["overridden"].startswith("invalid:")
    r = pr_judge.apply_guards({"valid": False, "why": "tier"}, "shared", set(), set(), False)
    assert r == {"effective": "fail-unproven", "overridden": "invalid:tier"}
