#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Vendor segment golden of the Qwen4-35B-A3B segment encoder (plan.md section 40.8, WP-ENCODE-GOLD).

  q4m_seg_golden.py --hf-dir D --corpus corpus.jsonl --grid grid.jsonl --out golden.json

Writes the vendor `Qwen4ChatEncoder.encode` segment list and ids of every corpus row and grid row.
Never committed: generated on the box on every run. Imports q4m_tok_oracle, never edits it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4m_tok_oracle  # noqa: E402

VENDOR_SHA256 = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
}


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def check_vendor(hf_dir):
    """Return None when every pinned file matches, else the failure line."""
    for name, want in VENDOR_SHA256.items():
        p = Path(hf_dir) / name
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
        if got != want:
            return f"SEG-GOLDEN-GEN FAIL file={name} sha256={got}"
    return None


def row_entry(enc, name, row):
    kw = {k: v for k, v in q4m_tok_oracle.tier_b_kwargs(row).items() if k != "tools"}
    expect = row.get("expect", "match")
    try:
        segs = enc.encode(q4m_tok_oracle.normalize_args(row["messages"]), row.get("tools") or None,
                          add_generation_prompt=True, **kw)
    except ValueError as e:
        return {"name": name, "expect": expect, "row": row, "rejected": f"{type(e).__name__}: {e}"}
    return {"name": name, "expect": expect, "row": row,
            "segs": [[s.text, s.allow_special] for s in segs if s.text],
            "ids": [int(x) for x in enc.to_tokens(segs)]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    bad = check_vendor(a.hf_dir)
    if bad:
        print(bad)
        return 2
    tok = q4m_tok_oracle.load_tokenizer(a.hf_dir)
    enc = sys.modules[f"{q4m_tok_oracle.PKG}.encoding_qwen4"].Qwen4ChatEncoder(tok)
    corpus, grid = read_rows(a.corpus), read_rows(a.grid)
    rows = [row_entry(enc, f"corpus-{i}", r) for i, r in enumerate(corpus)]
    rows += [row_entry(enc, r["name"], r) for r in grid]
    rejected = sum(1 for r in rows if "rejected" in r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"vendor_sha256": VENDOR_SHA256, "rows": rows}), encoding="utf-8")
    print(f"SEG-GOLDEN-GEN rows={len(rows)} rejected={rejected} grid={len(grid)} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
