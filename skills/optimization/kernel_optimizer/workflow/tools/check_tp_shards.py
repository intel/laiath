#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Check the per-rank buffers of a platform.tp Input Contract (benchmark_agent's TP reference path).

    python3 check_tp_shards.py <contract_meta.json>

For every io_buffers entry:
  * rank_paths present: tp.size files, each product(shape) x dtype bytes; with shard_axis +
    full_path, the rank files concatenated along shard_axis (rank order) must equal full_path
    byte for byte -- proves the shards and the unsharded tensor the reference was computed
    from describe the same data (a wrong split silently passes every per-rank size check);
  * no rank_paths: replicated, one file of shape x dtype bytes.
Prints one line per entry and TP_SHARDS_OK=1|0. Exit 1 on any failure.
Needs numpy only for the shard_axis reassembly check.
"""
import json
import os
import sys

W = {"fp32": 4, "float32": 4, "float": 4, "fp16": 2, "float16": 2, "half": 2, "bf16": 2, "bfloat16": 2,
     "fp64": 8, "float64": 8, "fp8": 1, "float8_e4m3fn": 1, "float8_e5m2": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4,
     "uint32": 4, "int64": 8, "uint64": 8, "int4": 0.5, "uint4": 0.5}


def nbytes(e):
    n = 1
    for d in e["shape"]:
        n *= d
    return int(n * W[e["dtype"].lower()])


def main():
    c = json.load(open(sys.argv[1]))
    m = c["meta"] if "meta" in c and "io_buffers" not in c else c
    tp = (m.get("platform") or {}).get("tp") or {}
    size = int(tp.get("size", 1))
    ok = True
    for kind in ("input_bins", "output_bins"):
        for e in m["io_buffers"][kind]:
            want = nbytes(e)
            rp = e.get("rank_paths")
            if not rp:
                got = os.path.getsize(e["path"]) if os.path.exists(e["path"]) else -1
                good = got == want
                print(f"{kind}/{e['name']}: replicated bytes={got} expected={want} {'OK' if good else 'FAIL'}")
                ok &= good
                continue
            if len(rp) != size:
                print(f"{kind}/{e['name']}: {len(rp)} rank_paths for tp.size {size} FAIL"); ok = False; continue
            sizes = [os.path.getsize(p) if os.path.exists(p) else -1 for p in rp]
            good = all(s == want for s in sizes)
            msg = f"{kind}/{e['name']}: sharded per-rank bytes={sizes} expected={want}"
            if good and "shard_axis" in e and e.get("full_path"):
                import numpy as np
                dt = {"fp32": np.float32, "float32": np.float32, "fp16": np.float16, "float16": np.float16,
                      "bf16": np.uint16, "bfloat16": np.uint16, "fp8": np.uint8, "uint8": np.uint8, "int8": np.int8,
                      "int32": np.int32, "uint32": np.uint32, "int64": np.int64}.get(e["dtype"].lower())
                if dt is None:
                    msg += " reassembly=SKIPPED(dtype)"
                else:
                    parts = [np.fromfile(p, dtype=dt).reshape(e["shape"]) for p in rp]
                    full = np.concatenate(parts, axis=int(e["shard_axis"]))
                    ref = np.fromfile(e["full_path"], dtype=dt)
                    same = ref.size == full.size and bool(np.array_equal(ref.reshape(full.shape), full))
                    msg += f" reassembly(axis {e['shard_axis']})={'OK' if same else 'FAIL'}"
                    good &= same
            print(msg + (" OK" if good else " FAIL"))
            ok &= good
    print(f"TP_SHARDS_OK={1 if ok else 0}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
