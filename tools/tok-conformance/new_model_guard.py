#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One-step per-model guard setup from a GGUF.

Usage: new_model_guard.py --key K --gguf G --hf-dir D [--capture-url URL]
       [--registry models.json] [--testdata-dir DIR] [--goldens-out FILE] [--fixtures-dir DIR]
       [--corpus corpus.jsonl] [--tokenizer-fixtures-cmd CMD]
Steps: (1) gguf_guard axes + GGUF-vs-HF diff (fail closed, exit 1 before anything is generated),
(2) extract the GGUF chat template into testdata, (3) gen_render_goldens.py, (4) gen_goldens.py
(tokenizer fixtures; needs transformers; CMD replaces the default script call, args --hf/--out/--model-key
are appended), (5) registry row (sha256 only, repo-relative paths), (6) tool fixtures only with --capture-url.
Prints C4 lines: GUARD-SKIPPED / GUARD-PENDING / GUARD-NA.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import gguf_guard  # noqa: E402


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        raise SystemExit(f"new_model_guard: {p} is outside the repo; the registry stores repo-relative paths only")


def capture_tool_call(url: str, out: Path) -> None:
    body = {"messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather",
                       "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                      "required": ["city"]}}}],
            "max_tokens": 128, "temperature": 0}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out.write_text(json.dumps({"request": body, "response": json.load(r)}, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--capture-url")
    ap.add_argument("--registry", default=str(HERE / "models.json"))
    ap.add_argument("--testdata-dir", default=str(REPO / "laiath/crates/laiath-model/src/testdata"))
    ap.add_argument("--goldens-out")
    ap.add_argument("--fixtures-dir")
    ap.add_argument("--corpus", default=str(HERE / "corpus.jsonl"))
    ap.add_argument("--tokenizer-fixtures-cmd")
    a = ap.parse_args(argv)
    key, gguf, registry = a.key, Path(a.gguf), Path(a.registry)
    if not gguf.is_file():
        print(f"GUARD-SKIPPED {key} reason=gguf-not-found")
        return 0

    report, rc, meta, axes = gguf_guard.analyse(gguf, Path(a.hf_dir), registry, key)
    for d in report["diffs"]:
        print(f"DIFF {d['axis']}: gguf={d['gguf']} hf={d['hf']}")
    if rc:
        return rc
    tmpl = axes["_template"]
    tdir = Path(a.testdata_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    tpl_path = tdir / f"{key}_chat_template.jinja"
    tpl_path.write_text(tmpl, encoding="utf-8", newline="")
    goldens = Path(a.goldens_out) if a.goldens_out else HERE / f"render_goldens_{key}.json"
    r = subprocess.run([sys.executable, str(HERE / "gen_render_goldens.py"), "--template", str(tpl_path),
                        "--corpus", a.corpus, "--out", str(goldens)], check=False)
    if r.returncode:
        print(f"new_model_guard: gen_render_goldens failed rc={r.returncode}", file=sys.stderr)
        return 1
    fdir = Path(a.fixtures_dir) if a.fixtures_dir else REPO / "laiath/crates/laiath-model/tests/fixtures" / key
    fdir.mkdir(parents=True, exist_ok=True)
    cmd = shlex.split(a.tokenizer_fixtures_cmd) if a.tokenizer_fixtures_cmd else [sys.executable, str(HERE / "gen_goldens.py")]
    r = subprocess.run(cmd + ["--hf", a.hf_dir, "--out", str(fdir), "--model-key", key], check=False)
    if r.returncode:
        print(f"new_model_guard: tokenizer fixtures failed rc={r.returncode}", file=sys.stderr)
        return 1

    import hashlib
    h = hashlib.sha256()
    with open(gguf, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    row = gguf_guard.build_row(axes, None, h.hexdigest(), meta.get("general.architecture"), tmpl)
    row["template_jinja"], row["render_goldens"], row["tokenizer_fixtures"] = _rel(tpl_path), _rel(goldens), _rel(fdir)
    if a.capture_url:
        out = fdir / f"tool_call_capture_{key}.json"
        capture_tool_call(a.capture_url, out)
        row["tools"]["fixtures"] = _rel(out)
    gguf_guard.write_row(registry, key, row)
    for f in ("thinking", "tools"):
        if not row[f]["applicable"]:
            print(f"GUARD-NA {key} {f} reason={row[f]['reason']}")
    if row["tools"]["applicable"] and not row["tools"]["fixtures"]:
        print(f"GUARD-PENDING {key} tool_call_fixtures (pass --capture-url)")
    print(f"registry row written: {key} -> {_rel(registry)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
