#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate the 9 ULT gate regression cases (bf16 output, 4096 elements).

Patterns mirror real kernel_optimizer workloads: magnitudes mixed from ~1e-6
(near-zero, relative error explodes) to ~8 (absolute error dominates the
budget if judged on the relative bar alone), plus pathological cases.

Run standalone or via run_gate_tests.py; deterministic seeds.
"""
import argparse
import os

import numpy as np

N = 4096
CASES = [
    # (name, expected PASS/FAIL, description)
    ("1_identical", True, "bit-identical candidate"),
    ("2_large_only_rel", True, "large-magnitude drift, rel<=1% -> abs bar would fail"),
    ("3_tiny_only_abs", True, "near-zero drift, abs<=1e-2 -> rel bar would explode"),
    ("4_antiparallel", False, "out-of-phase: every element fails both bars"),
    ("5_2pct_within_allowance", True, "2% elements fail the pair, all within 10x cap"),
    ("6_5pct_over_allowance", False, "5% elements fail the pair -- over the 3% allowance"),
    ("7_nan_cand", False, "NaN in candidate -> MANDATORY finite gate"),
    ("8_inf_cand", False, "Inf in candidate -> MANDATORY finite gate"),
    ("9_nan_ref", False, "NaN in reference bin -> corrupt golden, refuse"),
    ("10_outlier_over_cap", False, "2% elements fail at 500x the cap -> cap rejects them"),
]


def bf16_bytes(a):
    """fp32 ndarray -> bf16 bytes (truncated high 16 bits)."""
    u = (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return u.astype("<u2").tobytes()


def write_case(out_dir, name, ref, cand):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "ref.bin"), "wb") as f:
        f.write(bf16_bytes(ref))
    with open(os.path.join(d, "cand.bin"), "wb") as f:
        f.write(bf16_bytes(cand))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="bins")
    args = ap.parse_args()

    base = np.random.default_rng(0).uniform(-8, 8, N).astype(np.float32)
    tiny = np.random.default_rng(1).uniform(-1e-6, 1e-6, 8)
    base[:8] = tiny
    base[8] = 0.0

    write_case(args.out_dir, "1_identical", base, base.copy())

    d = base * (1 + np.random.default_rng(2).uniform(-0.008, 0.008, N))
    d[:8] = base[:8] * (1 + np.random.default_rng(3).uniform(-0.5, 0.5, 8))
    write_case(args.out_dir, "2_large_only_rel", base, d)

    dd = base.copy()
    dd[:8] = base[:8] + np.random.default_rng(4).uniform(-5e-7, 5e-7, 8)
    write_case(args.out_dir, "3_tiny_only_abs", base, dd)

    write_case(args.out_dir, "4_antiparallel", base, -base)

    e = base.copy()
    e[:80] = base[:80] + 0.04  # 80/4096 = 2.0%; g=4 (within 10x cap) -> PASS
    write_case(args.out_dir, "5_2pct_within_allowance", base, e)

    f = base.copy()
    f[:210] = base[:210] + 5.0  # 210/4096 = 5.1% -> over allowance
    write_case(args.out_dir, "6_5pct_over_allowance", base, f)

    g = base.copy()
    g[:80] = np.nan
    write_case(args.out_dir, "7_nan_cand", base, g)

    h = base.copy()
    h[7] = np.inf
    write_case(args.out_dir, "8_inf_cand", base, h)

    r9 = base.copy()
    r9[3] = np.nan
    write_case(args.out_dir, "9_nan_ref", r9, base.copy())

    c10 = base.copy()
    c10[:80] = base[:80] + 5.0  # 80/4096 = 2.0% but g=500 > 10x cap -> FAIL
    write_case(args.out_dir, "10_outlier_over_cap", base, c10)

    print(f"wrote {len(CASES)} cases to {args.out_dir}")


if __name__ == "__main__":
    main()