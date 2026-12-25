#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Top-k routing margin of a captured router-score tensor (MoE near-tie check).

    python3 topk_margin.py <scores.bin> --dtype bf16|fp16|fp32 --tokens T --experts E --k K \
        [--min-gap 1e-3]

A token whose k-th and (k+1)-th router scores are nearly equal selects a
different expert set after any harmless rounding difference (another reduction
order, another accumulation precision), and its whole output then differs from
the reference. A correct candidate can fail the gate on such a token. Run this
on the router scores (logits or post-softmax, whatever the top-k is taken on)
of the reference run before the Design Loop.

Prints:
    TOPK_MARGIN: tokens=<T> k=<K> min_gap=<x> min_rel_gap=<x> near_tie_tokens=<n> [list of the first 16]
    TOPK_MARGIN_OK=1|0      (0 = at least one token below --min-gap relative gap)
rel_gap = (s_k - s_{k+1}) / max(|s_k|, 1e-6), scores sorted descending per token.
"""
import argparse
import sys

import numpy as np


def load(path, dtype, n):
    raw = np.fromfile(path, dtype=np.uint16 if dtype in ("bf16", "fp16") else np.float32)
    if raw.size != n:
        sys.exit(f"TOPK_MARGIN: {path} holds {raw.size} elements, expected {n}")
    if dtype == "bf16":
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if dtype == "fp16":
        return raw.view(np.float16).astype(np.float32)
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--experts", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--min-gap", type=float, default=1e-3, help="relative gap below which a token is a near tie")
    a = ap.parse_args()
    if not 0 < a.k < a.experts:
        sys.exit("TOPK_MARGIN: need 0 < k < experts")
    s = load(a.scores, a.dtype, a.tokens * a.experts).reshape(a.tokens, a.experts)
    srt = -np.sort(-s, axis=1)
    gap = srt[:, a.k - 1] - srt[:, a.k]
    rel = gap / np.maximum(np.abs(srt[:, a.k - 1]), 1e-6)
    near = np.nonzero(rel < a.min_gap)[0]
    print(f"TOPK_MARGIN: tokens={a.tokens} k={a.k} min_gap={gap.min():.3e} min_rel_gap={rel.min():.3e} "
          f"near_tie_tokens={near.size} {near[:16].tolist()}")
    print(f"TOPK_MARGIN_OK={0 if near.size else 1}")


if __name__ == "__main__":
    main()
