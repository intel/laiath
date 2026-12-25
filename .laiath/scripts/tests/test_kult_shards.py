# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kult_shards as ks  # noqa: E402

# 4 lines copied from runs/repo-ult-20261217T111744Z/kult.log (638, 649, 651, 688)
EXCERPT = """     Running tests/argmax_host_usm_ult.rs (target/debug/deps/argmax_host_usm_ult-426d8fb1626e3013)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.18s
     Running tests/bf16w_kernel_test.rs (target/debug/deps/bf16w_kernel_test-9de1b733e2bcad74)
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 112.98s
"""


def test_parse_costs_excerpt_and_sum():
    c = ks.parse_costs(EXCERPT)
    assert c == {"argmax_host_usm_ult": 0.18, "bf16w_kernel_test": 112.98}
    c2 = ks.parse_costs(EXCERPT + EXCERPT)
    assert abs(c2["bf16w_kernel_test"] - 225.96) < 1e-9
    assert ks.parse_costs("nothing here") == {}


def test_assign_lpt_and_median():
    r = ks.assign(["a", "b", "c", "d"], {"a": 10, "b": 6, "c": 5, "d": 4}, ["x", "y"])
    assert r == [{"box": "x", "stems": ["a", "d"], "est_s": 14}, {"box": "y", "stems": ["b", "c"], "est_s": 11}]
    # unknown stem takes the median of the known costs (10, 2 -> 6)
    r = ks.assign(["a", "b", "u"], {"a": 10, "b": 2}, ["x", "y"])
    assert sum(b["est_s"] for b in r) == 18
    assert r[0]["stems"] == ["a"] and r[1]["stems"] == ["b", "u"]
    # no history: all 1.0
    r = ks.assign(["a", "b", "c"], {}, ["x", "y"])
    assert [b["est_s"] for b in r] == [2, 1]


def test_assign_ties_empty_box_every_stem_once():
    r = ks.assign(["b", "a"], {"a": 1, "b": 1}, ["x", "y", "z"])
    assert r[0]["stems"] == ["a"] and r[1]["stems"] == ["b"] and r[2] == {"box": "z", "stems": [], "est_s": 0}
    stems = ["s%d" % i for i in range(9)]
    costs = {s: float(i % 3 + 1) for i, s in enumerate(stems)}
    r = ks.assign(stems, costs, ["x", "y"])
    assert sorted(s for b in r for s in b["stems"]) == sorted(stems)
    assert r == ks.assign(stems, costs, ["x", "y"])


def _shard(box, result, reason="", stems=(), exit_=None, counts=None, failed=(), gpu="yes"):
    return {"box": box, "exec_id": "h-" + box, "stems": list(stems), "est_s": 5, "gpu": gpu,
            "stage": {"result": result, "exit": exit_, "reason": reason, "wall_s": 3, "counts": counts,
                      "failed_tests": list(failed), "quarantined_tests": [], "log": "l-" + box}}


def test_merge_4x4_table():
    names = ["pass", "fail", "not-run", "infra-interrupted"]
    table = {
        ("pass", "pass"): ("pass", ""),
        ("pass", "fail"): ("fail", "b:rb"),
        ("pass", "not-run"): ("not-run", "b:rb"),
        ("pass", "infra-interrupted"): ("infra-interrupted", "b:rb"),
        ("fail", "pass"): ("fail", "a:ra"),
        ("fail", "fail"): ("fail", "a:ra"),
        ("fail", "not-run"): ("fail", "a:ra"),
        ("fail", "infra-interrupted"): ("fail", "a:ra"),
        ("not-run", "pass"): ("not-run", "a:ra"),
        ("not-run", "fail"): ("fail", "b:rb"),
        ("not-run", "not-run"): ("not-run", "a:ra"),
        ("not-run", "infra-interrupted"): ("infra-interrupted", "b:rb"),
        ("infra-interrupted", "pass"): ("infra-interrupted", "a:ra"),
        ("infra-interrupted", "fail"): ("fail", "b:rb"),
        ("infra-interrupted", "not-run"): ("infra-interrupted", "a:ra"),
        ("infra-interrupted", "infra-interrupted"): ("infra-interrupted", "a:ra"),
    }
    assert len(table) == 16
    for p in itertools.product(names, names):
        sh = [_shard("a", p[0], "" if p[0] == "pass" else "ra", ["s1"]),
              _shard("b", p[1], "" if p[1] == "pass" else "rb", ["s2"])]
        st, _ = ks.merge(sh, ["s1", "s2"], 9, "L")
        assert (st["result"], st["reason"]) == table[p], p


def test_merge_other_result_ranks_not_run():
    sh = [_shard("a", "env-error", "boom", ["s1"]), _shard("b", "pass", "", ["s2"])]
    st, _ = ks.merge(sh, ["s1", "s2"], 1, "L")
    assert (st["result"], st["reason"]) == ("not-run", "a:boom")


def test_merge_coverage_gap_and_duplicate():
    sh = [_shard("a", "pass", "", ["s1"]), _shard("b", "pass", "", ["s2"])]
    st, _ = ks.merge(sh, ["s1", "s2", "s3"], 1, "L")
    assert (st["result"], st["reason"]) == ("not-run", "shard-coverage:1 missing")
    sh = [_shard("a", "pass", "", ["s1", "s2"]), _shard("b", "pass", "", ["s2"])]
    st, _ = ks.merge(sh, ["s1", "s2"], 1, "L")
    assert (st["result"], st["reason"]) == ("not-run", "shard-coverage:1 missing")


def test_merge_shard_prefix_has_no_box_prefix():
    sh = [_shard("a", "not-run", "shard-empty", ["s1"]), _shard("b", "pass", "", ["s2"])]
    st, _ = ks.merge(sh, ["s1", "s2"], 1, "L")
    assert st["reason"] == "shard-empty"


def test_merge_exit_counts_failed_gpu_keys():
    sh = [_shard("a", "pass", "", ["s1"], exit_=0, counts={"passed": 3, "failed": 0}),
          _shard("b", "fail", "x", ["s2"], exit_=101, counts={"passed": 2, "failed": 1}, failed=["t1"], gpu="no"),
          _shard("c", "fail", "y", [], exit_=2, counts=None, failed=["t2"])]
    st, gpu = ks.merge(sh, ["s1", "s2"], 7, "LOG")
    assert st["exit"] == 101 and st["counts"] == {"passed": 5, "failed": 1}
    assert st["failed_tests"] == ["t1", "t2"] and gpu == "no"
    assert st["quarantined_tests"] == [] and st["wall_s"] == 7 and st["log"] == "LOG"
    assert set(st) == {"result", "exit", "reason", "wall_s", "counts", "failed_tests", "quarantined_tests", "log", "shards"}
    assert set(st["shards"][0]) == {"box", "exec_id", "stems", "est_s", "result", "reason", "exit", "wall_s", "counts", "failed_tests", "log"}
    st, gpu = ks.merge([_shard("a", "pass", "", ["s1"], exit_=0), _shard("b", "pass", "", ["s2"], exit_=0)], ["s1", "s2"], 1, "L")
    assert st["exit"] == 0 and st["counts"] is None and gpu == "yes"
    st, _ = ks.merge([_shard("a", "not-run", "r", ["s1"]), _shard("b", "not-run", "r", ["s2"])], ["s1", "s2"], 1, "L")
    assert st["exit"] is None


def test_merge_stamp_changed_drops_failures():
    sh = [_shard("a", "infra-interrupted", "stamp-changed", ["s1"], failed=["bad"]),
          _shard("b", "pass", "", ["s2"], failed=["ok"])]
    st, _ = ks.merge(sh, ["s1", "s2"], 1, "L")
    assert st["failed_tests"] == ["ok"] and st["result"] == "infra-interrupted"


def _bm(**kw):
    return {k: {"LAIATH_GPU_EXEC": v} for k, v in kw.items()}


def _ex(h):
    return "python remote_test.py --box u@%s --" % h


def test_check_boxes():
    bm = _bm(primary=_ex("h1"), b2=_ex("h2"), b3=_ex("h3"))
    assert ks.check_boxes("all", bm, {}) == (["primary", "b2", "b3"], "")
    assert ks.check_boxes(" b2 , b3 ,", bm, {}) == (["b2", "b3"], "")
    assert ks.check_boxes("all", {}, {})[1].startswith("no named boxes for this task")
    assert ks.check_boxes("b2,b2", bm, {}) == ([], "duplicate box b2")
    assert ks.check_boxes("b2", bm, {}) == ([], "needs at least two boxes, got 1")
    assert ks.check_boxes("b2,zz", bm, {}) == ([], "unknown box zz (known: primary,b2,b3)")
    assert ks.check_boxes("b2,loc", _bm(b2=_ex("h2"), loc="local"), {}) == ([], "box loc is local")
    assert ks.check_boxes("b2,e", _bm(b2=_ex("h2"), e=""), {}) == ([], "box e is local")
    assert ks.check_boxes("b2,b3", bm, {"LAIATH_GPU_BOX": "x"}) == ([], "LAIATH_GPU_BOX is set (ambiguous primary)")
    assert ks.check_boxes("b2,b3", _bm(b2=_ex("h2"), b3=_ex("h2")), {}) == ([], "boxes b2 and b3 share host u@h2")


def test_check_boxes_slug_collision():
    bm = _bm(**{"a.b": _ex("h1"), "a_b": _ex("h2"), "c": _ex("h3")})
    d = ks.check_boxes("a.b,a_b", bm, {})[1]
    assert d == "BOX-SLUG-COLLISION a.b a_b slug=a_b"
    assert ks.check_boxes("all", bm, {})[1].startswith("BOX-SLUG-COLLISION")
    bm2 = _bm(**{"Ab": _ex("h1"), "aB": _ex("h2")})
    assert ks.check_boxes("Ab,aB", bm2, {})[1] == "BOX-SLUG-COLLISION Ab aB slug=ab"


def test_resolve_boxes_matrix():
    rb = ks.resolve_boxes
    two = _bm(primary=_ex("h1"), b2=_ex("h2"))
    assert rb("", {}, {}) == ([], [], "")
    assert rb(None, _bm(primary=_ex("h1")), {}) == ([], [], "")
    assert rb("", two, {}) == (["primary", "b2"], [], "")
    assert rb("  ", two, {}) == (["primary", "b2"], [], "")
    assert rb("", two, {"LAIATH_GPU_BOX": "b2"}) == ([], ["reason=gpu-box-set"], "")
    assert rb("", two, {"LAIATH_GPU_BOX": ""}) == (["primary", "b2"], [], "")
    assert rb("", _bm(primary="local", b2=_ex("h2"), b3=_ex("h3")), {}) == ([], ["reason=local-primary"], "")
    n, notes, e = rb("", _bm(primary=_ex("h1"), loc="local", b3=_ex("h3")), {})
    assert (n, notes, e) == (["primary", "b3"], ["box=loc reason=local"], "")
    n, notes, e = rb("", _bm(primary=_ex("h1"), b2=_ex("h1"), b3=_ex("h3")), {})
    assert (n, notes, e) == (["primary", "b3"], ["box=b2 reason=same-host:primary"], "")
    n, notes, e = rb("", _bm(primary=_ex("h1"), **{"a.b": _ex("h2"), "a_b": _ex("h3")}), {})
    assert (n, notes, e) == (["primary", "a.b"], ["box=a_b reason=slug:a.b"], "")
    # fewer than two kept after skips
    n, notes, e = rb("", _bm(primary=_ex("h1"), b2=_ex("h1")), {})
    assert (n, notes, e) == ([], ["box=b2 reason=same-host:primary"], "")
    assert rb("off", two, {}) == ([], [], "")
    assert rb("primary,b2", two, {}) == (["primary", "b2"], [], "")
    assert rb("primary,zz", two, {})[2].startswith("unknown box zz")
    bm = _bm(**{"a.b": _ex("h1"), "a_b": _ex("h2")})
    assert rb("a.b,a_b", bm, {}) == ([], [], "BOX-SLUG-COLLISION a.b a_b slug=a_b")
