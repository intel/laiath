# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rewrite the input contract's RELATIVE buffer/baseline paths into absolute
paths anchored at this pilot directory. Run once on the target box before
launching the workflow (paths are stored relative so the case is
machine-independent in git).

Usage:  python fix_contract_paths.py   (rewrites input_contract.json in place)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CONTRACT = os.path.join(HERE, "input_contract_v2.json")

with open(CONTRACT, encoding="utf-8") as f:
    c = json.load(f)

meta = c["meta"]
meta["baseline"]["source_path"] = os.path.join(HERE, meta["baseline"]["source_path"])
for grp in ("input_bins", "output_bins"):
    for b in meta["io_buffers"][grp]:
        b["path"] = os.path.join(HERE, b["path"])

with open(CONTRACT, "w", encoding="utf-8") as f:
    json.dump(c, f, indent=1)
print("contract paths absolutized under", HERE)
