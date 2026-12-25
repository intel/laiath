#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""U-WP16 rows for model_intake.py and scope_validate.gguf_task (intake.json)."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = (HERE / "..").resolve()
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(HERE))

import model_intake as mi  # noqa: E402
import scope_validate as sv  # noqa: E402
from gguf_fixture import minimal_dense  # noqa: E402


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _leftovers(td):
    return sorted(str(p.relative_to(td)) for p in Path(td).rglob("*") if p.is_file())


def test_local_gguf():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        g = minimal_dense(d / "m.gguf")
        t = d / "task"
        assert mi.main([str(g), "--task-dir", str(t)]) == 0
        rec = json.loads((t / "intake.json").read_text(encoding="utf-8"))
        assert rec["form"] == "gguf" and rec["converted"] is False and rec["sha256"] == _sha(g)
        assert rec["gguf_path"] == str(g)
        assert sv.gguf_task(t) is True


def test_gguf_task_legacy():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        assert sv.gguf_task(t) is False
        (t / "intake.json").write_text("{}", encoding="utf-8")
        assert sv.gguf_task(t) is True


def test_hf_converter_cmd_and_gguf():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = d / "hfdir"
        src.mkdir()
        seen = []

        def runner(cmd):
            seen.append(cmd)
            minimal_dense(Path(cmd[-1]))
            return 0

        t = d / "t1"
        rec = mi.run_intake(str(src), t, converter_cmd="conv {src} {out}", runner=runner)
        assert rec["form"] == "hf" and rec["converted"] is True
        assert seen[0][0] == "conv" and seen[0][1] == str(src)
        assert rec["sha256"] == _sha(rec["gguf_path"]) and sv.gguf_task(t) is True
        g = minimal_dense(d / "user.gguf")
        t2 = d / "t2"
        rec2 = mi.run_intake(str(src), t2, gguf=str(g))
        assert rec2["form"] == "hf" and rec2["converted"] is False and rec2["sha256"] == _sha(g)
        assert rec2["sha256"] == rec["sha256"]  # same bytes either way


def test_hf_neither_exits_3():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "hf").mkdir()
        t = d / "t"
        assert mi.main([str(d / "hf"), "--task-dir", str(t)]) == 3
        assert not (t / "intake.json").exists() and _leftovers(t) == []


def test_url_fetcher_sha():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = minimal_dense(d / "src.gguf")
        data = src.read_bytes()
        t = d / "t"
        rec = mi.run_intake("https://example.invalid/x/model.gguf?dl=1", t, fetcher=lambda u: data)
        assert rec["form"] == "gguf" and rec["sha256"] == hashlib.sha256(data).hexdigest()
        assert Path(rec["gguf_path"]).read_bytes() == data and sv.gguf_task(t) is True


def test_failure_atomic():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def boom(u):
            raise OSError("net down")

        t = d / "t"
        try:
            mi.run_intake("https://example.invalid/model.gguf", t, fetcher=boom)
            assert False, "expected IntakeError"
        except mi.IntakeError:
            pass
        assert _leftovers(t) == [] and sv.gguf_task(t) is False

        def bad(cmd):
            Path(cmd[-1]).write_bytes(b"partial")
            return 1

        t2 = d / "t2"
        (d / "hf").mkdir()
        try:
            mi.run_intake(str(d / "hf"), t2, converter_cmd="c {src} {out}", runner=bad)
            assert False, "expected IntakeError"
        except mi.IntakeError:
            pass
        assert _leftovers(t2) == []
        # second run starts clean
        g = minimal_dense(d / "ok.gguf")
        assert mi.main([str(g), "--task-dir", str(t2)]) == 0


def test_paper_intake_lists_links_and_is_not_a_gguf_task():
    """G4 (telemetry 20261110): an arXiv url is an input; the HF link lives in a PDF link annotation, not in the text."""
    pdf = (b"%PDF-1.4\n1 0 obj\n<< /Type /Annot /Subtype /Link /A << /S /URI /URI (https://huggingface.co/ExampleOrg/Decision-8B) >> >>\n"
           b"endobj\n2 0 obj\n<< /URI (https://github.com/exampleorg/decision) >>\nendobj\n%%EOF\n")
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "task"
        rec = mi.paper_intake("https://arxiv.org/pdf/2610.17309", t, fetcher=lambda u: pdf)
        assert rec["form"] == "paper" and rec["arxiv_id"] == "2610.17309"
        urls = {c["url"]: c["kind"] for c in rec["candidates"]}
        assert urls == {"https://huggingface.co/ExampleOrg/Decision-8B": "hf", "https://github.com/exampleorg/decision": "github"}
        assert (t / "paper-intake.json").is_file() and not (t / "intake.json").exists()
        assert sv.gguf_task(t) is False
        assert mi.arxiv_id("https://arxiv.org/abs/2610.17309v2") == "2610.17309" and mi.arxiv_id("https://example.com/x.gguf") is None


def test_paper_intake_failure_leaves_nothing():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "task"
        try:
            mi.paper_intake("https://arxiv.org/abs/2610.17309", t, fetcher=lambda u: b"<html>not a pdf</html>")
            raise AssertionError("expected IntakeError")
        except mi.IntakeError:
            pass
        assert _leftovers(t) == []


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"model_intake {name[5:]} ok")
    print("SUITE model_intake OK")


if __name__ == "__main__":
    main()
