#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""testset_modes: catalog, combo key, expansion, engagement pattern, conflict scan."""
import re
import sys
from pathlib import Path

import yaml

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, SCRIPTS_DIR)
import testset_modes as tm  # noqa: E402

CAT = tm.load_catalog()


def _case(**kw):
    c = {"id": "T01", "modes": ["ar", "spec+batch"],
         "mode_args": {"spec": ["--dspark-draft", "p"]},
         "server": {"argv": ["--max-ctx", "4096"]}, "run": {"cmd": "python3 drv.py"}}
    c.update(kw)
    return c


def test_catalog_loads():
    assert len(CAT["pairs"]) == 5
    assert set(CAT["modes"]) == {"ar", "spec", "radix", "batch", "vision"}


def test_combo_key_sorted():
    assert tm.combo_key("spec+batch") == "batch+spec"
    assert tm.combo_key(["b", "a"]) == "a+b"


def test_driver_modes_ast():
    assert tm.driver_modes(["x=1", "MODES_SUPPORTED = ('ar', 'spec')"]) == {"ar", "spec"}
    assert tm.driver_modes(['MODES_SUPPORTED = ["batch"]']) == {"batch"}
    assert tm.driver_modes(["print('MODES_SUPPORTED = (1,)')", "x = 2"]) is None


def test_expand_case():
    insts, f = tm.expand_case(_case(), CAT, {"ar", "spec", "batch"})
    assert f == [] and [i["id"] for i in insts] == ["T01@ar", "T01@batch+spec"]
    i = insts[1]
    assert i["server"]["argv"] == ["--max-ctx", "4096", "--dspark-draft", "p"]
    assert i["run"]["cmd"].startswith("export LAIATH_VALIDATION_MODE=batch+spec LAIATH_MODE_ARGV=")
    assert i["run"]["cmd"].endswith("python3 drv.py")
    pats = [e["pattern"] for e in i["evidence_required"]]
    spec = next(p for p in pats if " spec " in p)
    assert re.search(spec, "MODE-ENGAGED spec rounds=3 accepted=1")
    assert re.search(spec, "MODE-ENGAGED spec rounds=12 accepted=10")
    assert not re.search(spec, "MODE-ENGAGED spec rounds=0 accepted=1")
    assert not re.search(spec, "MODE-ENGAGED spec rounds=3 accepted=0")
    assert not any(" ar " in p for p in pats)


def test_conflicts():
    inst = tm.expand_case(_case(modes=["spec"]), CAT, {"spec"})[0][0]
    assert tm.conflicts(inst, CAT) == []
    inst["server"]["argv"].append("--no-mtp")
    assert any("server.argv" in m for m in tm.conflicts(inst, CAT))
    c2 = _case(modes=["spec"], run={"cmd": 'export LAIATH_ME_EXTRA_ARGV="--x --no-dspark"; python3 d.py'})
    inst2 = tm.expand_case(c2, CAT, {"spec"})[0][0]
    assert any("--no-dspark" in m for m in tm.conflicts(inst2, CAT))
    c3 = _case(modes=["spec"], run={"cmd": "python3 d.py --logprobs 5"})
    inst3 = tm.expand_case(c3, CAT, {"spec"})[0][0]
    assert any("logprobs" in m for m in tm.conflicts(inst3, CAT))


def test_unsupported_and_no_driver():
    insts, f = tm.expand_case(_case(), CAT, {"ar"})
    assert [i["id"] for i in insts] == ["T01@ar"] and f[0][0] == "mode-unsupported"
    insts, f = tm.expand_case(_case(), CAT, None)
    assert insts == [] and len(f) == 1 and f[0][0] == "mode-unsupported"


def test_expand_testset(tmp_path):
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "drv.py").write_text("MODES_SUPPORTED = ('ar', 'spec')\n", encoding="utf-8")
    case = {"id": "T01", "modes": ["ar", "spec"], "run": {"cmd": "python3 drv.py"}}
    data = {"cases": [case, {"id": "T02", "run": {"cmd": "echo"}}]}
    (tmp_path / "validation-testset.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    insts, f = tm.expand_testset(tmp_path, CAT)
    assert [i["id"] for i in insts] == ["T01@ar", "T01@spec"] and f == []


def test_no_modes_no_output(tmp_path):
    data = {"cases": [{"id": "T01", "run": {"cmd": "echo"}}]}
    (tmp_path / "validation-testset.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    assert tm.expand_testset(tmp_path, CAT) == ([], [])
    assert tm.expand_testset(tmp_path / "missing", CAT) == ([], [])


def test_case_modes_dedupes_repeated_combos():
    assert tm.case_modes({"modes": ["spec+batch", "batch+spec", "ar", "ar"]}) == ["batch+spec", "ar"]
    insts, _f = tm.expand_case(_case(modes=["spec", "spec"]), CAT, {"spec"})
    assert [i["id"] for i in insts] == ["T01@spec"]


def test_prefix_quotes_round_trip_through_conflicts():
    case = _case(modes=["spec"], mode_args={"spec": ['--x="a b"', "$HOME", "--no-mtp"]})
    inst = tm.expand_case(case, CAT, {"spec"})[0][0]
    inst["server"]["argv"] = []
    cmd = inst["run"]["cmd"]
    assert "LAIATH_MODE_ARGV='" in cmd
    # the exported value reads back as the original argv words
    val = tm._ARGV_EXPORT_RE.findall(cmd)[0][1]
    assert tm._tokens(tm._tokens(val)[0]) == ['--x=a b', "$HOME", "--no-mtp"]
    assert any("--no-mtp" in c and "exported" in c for c in tm.conflicts(inst, CAT))
