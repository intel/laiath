# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V11: compare.py quarantines a listed request with no HF reference (template raises); unlisted still raises."""
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "tok-conformance"))
import compare  # noqa: E402

IDS = [1, 2, 3]


class FakeTok:
    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=True, **kw):
        if msgs and msgs[0].get("content") == "RAISE":
            raise RuntimeError("UndefinedError: 'str object' has no attribute 'items'")
        return list(IDS)

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def _setup(tmp_path, monkeypatch, quarantine, contents=("ok0", "RAISE", "ok2"), n_dump=2):
    stub = types.ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*a, **k):
            return FakeTok()

    stub.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", stub)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": c}]})
                                for c in contents) + "\n", encoding="utf-8")
    dump = tmp_path / "dump.jsonl"
    dump.write_text("\n".join(json.dumps({"i": i, "n": len(IDS), "ids": IDS}) for i in range(n_dump)) + "\n",
                    encoding="utf-8")
    argv = ["compare.py", "--corpus", str(corpus), "--laiath-ids", str(dump), "--hf", "fake"]
    if quarantine is not None:
        q = tmp_path / "q.json"
        q.write_text(json.dumps({"divergences": [{"request_index": quarantine, "reason": "no-reference: test"}]}),
                     encoding="utf-8")
        argv += ["--expected-divergences", str(q)]
    monkeypatch.setattr(sys, "argv", argv)


def test_listed_no_reference_is_quarantined(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch, 1)
    with pytest.raises(SystemExit) as ei:
        compare.main()
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert "request#1: NO REFERENCE (quarantined: no-reference: test)" in out
    assert "requests compared: 3" in out
    assert "quarantined:       1" in out
    assert "bit-identical:     2" in out
    assert "!! request#" not in out
    assert "COUNT MISMATCH" not in out


def test_listed_in_middle_next_request_reads_dump_line_1(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch, 1)
    with pytest.raises(SystemExit) as ei:
        compare.main()
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert "request#0: PASS" in out
    assert "request#2: PASS" in out  # reads dump line 1 (i=1), not a misaligned line
    assert "!! request#" not in out


def test_unconsumed_dump_slot_would_misalign(tmp_path, monkeypatch, capsys):
    # positive control: a dump with a line for the rejected request (3 lines) is flagged
    _setup(tmp_path, monkeypatch, 1, n_dump=3)
    with pytest.raises(SystemExit):
        compare.main()
    assert "COUNT MISMATCH" in capsys.readouterr().out


def test_unlisted_no_reference_propagates(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, None)
    with pytest.raises(RuntimeError):
        compare.main()


def _write_div(tmp_path, monkeypatch, entry, dump_ids=None, contents=("ok0", "RAISE", "ok2"), n_dump=3):
    _setup(tmp_path, monkeypatch, None, contents=contents, n_dump=n_dump)
    q = tmp_path / "sub.json"
    q.write_text(json.dumps({"divergences": [entry]}), encoding="utf-8")
    sys.argv += ["--expected-divergences", str(q)]
    if dump_ids is not None:
        (tmp_path / "dump.jsonl").write_text(
            "\n".join(json.dumps({"i": i, "n": len(x), "ids": x}) for i, x in enumerate(dump_ids)) + "\n",
            encoding="utf-8")
    return q


SUB_ENTRY = {"request_index": 1, "reason": "reference-substitute: test",
             "substitute_messages": [{"role": "user", "content": "sub"}],
             "substitute_paths": ["messages[0].content"]}


def test_substitute_row_compared(tmp_path, monkeypatch, capsys):
    _write_div(tmp_path, monkeypatch, SUB_ENTRY)
    with pytest.raises(SystemExit) as ei:
        compare.main()
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert "request#1: PASS (len=3, substituted reference)" in out
    assert "substituted:       1" in out
    assert "quarantined:       0" in out
    assert "request#2: PASS (len=3)" in out
    assert "COUNT MISMATCH" not in out


def test_substitute_mismatch_is_hard(tmp_path, monkeypatch, capsys):
    _write_div(tmp_path, monkeypatch, SUB_ENTRY, dump_ids=[IDS, [1, 2, 9], IDS])
    with pytest.raises(SystemExit) as ei:
        compare.main()
    assert ei.value.code == 1
    out = capsys.readouterr().out
    assert "### request#1 FAIL" in out
    assert "divergent (hard):  1" in out


def test_load_expected_divergences_skips_substitutes(tmp_path, monkeypatch):
    q = _write_div(tmp_path, monkeypatch, SUB_ENTRY)
    assert compare.load_expected_divergences(str(q)) == {}


def test_substitute_stale_is_hard(tmp_path, monkeypatch, capsys):
    _write_div(tmp_path, monkeypatch, SUB_ENTRY, contents=("ok0", "fine", "ok2"))
    with pytest.raises(SystemExit) as ei:
        compare.main()
    assert ei.value.code == 1
    out = capsys.readouterr().out
    assert "request#1: SUBSTITUTE-STALE (reference exists)" in out
    assert "divergent (hard):  1" in out


def test_substitute_extra_diff_rejected(tmp_path, monkeypatch, capsys):
    entry = dict(SUB_ENTRY, substitute_messages=[{"role": "system", "content": "sub"}])
    _write_div(tmp_path, monkeypatch, entry)
    with pytest.raises(SystemExit) as ei:
        compare.main()
    assert ei.value.code != 0
    assert "messages[0].role" in capsys.readouterr().err
