#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Make a TP test case for the TP golden ULT: bins + an Input Contract meta.

    python3 gen_tp2_gemv_case.py <out_dir> [--n 4096] [--k 4096] [--tp 2]

y[N] fp32 = W[N, K] fp16 @ x[K] fp16, row-parallel: rank r gets W[:, r*K/T:(r+1)*K/T]
and the matching x slice (rank_paths); the reference y is the full product (one file,
replicated -> the framework also requires byte-identical ranks). Writes
<out_dir>/contract_meta.json for workflow/tools/gen_ult_config.py.
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--n", type=int, default=4096)
ap.add_argument("--k", type=int, default=4096)
ap.add_argument("--tp", type=int, default=2)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
rng = np.random.default_rng(0)
W = (rng.standard_normal((a.n, a.k)) * 0.05).astype(np.float16)
x = rng.standard_normal(a.k).astype(np.float16)
y = (W.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
kr = a.k // a.tp
wp, xp = [], []
for r in range(a.tp):
    p = os.path.join(a.out_dir, f"w_rank{r}.bin"); np.ascontiguousarray(W[:, r * kr:(r + 1) * kr]).tofile(p); wp.append(p)
    p = os.path.join(a.out_dir, f"x_rank{r}.bin"); x[r * kr:(r + 1) * kr].tofile(p); xp.append(p)
yp = os.path.join(a.out_dir, "y_ref.bin"); y.tofile(yp)
wf = os.path.join(a.out_dir, "w_full.bin"); W.tofile(wf)
xf = os.path.join(a.out_dir, "x_full.bin"); x.tofile(xf)
meta = {
    "contract_version": "1.0",
    "kernel": {"name": f"tp{a.tp}_rowparallel_gemv_allreduce", "op_kind": "gemv",
               "combination": [f"tp{a.tp}_rowparallel_gemv_allreduce"], "fusion_scope": "one_kernel"},
    "platform": {"device": "Xe2-BMG B70", "backend": "sycl-esimd", "gpu_ids": ",".join(str(i) for i in range(a.tp)),
                 "tp": {"size": a.tp, "comm": "in_kernel_p2p", "allreduces_per_call": 1, "allreduce_bytes": a.n * 4}},
    "precision": {"dtype": "fp16", "accum_dtype": "fp32"},
    "baseline": {"kind": "reference_impl", "source_path": os.path.abspath(__file__), "callable": None},
    "tolerance": {"metric": "default", "value": 0.01},
    "io_buffers": {"format": "bin",
                   "input_bins": [{"name": "w", "path": wp[0], "rank_paths": wp, "shard_axis": 1, "full_path": wf, "shape": [a.n, kr], "dtype": "fp16"},
                                  {"name": "x", "path": xp[0], "rank_paths": xp, "shard_axis": 0, "full_path": xf, "shape": [kr], "dtype": "fp16"}],
                   "output_bins": [{"name": "y", "path": yp, "shape": [a.n], "dtype": "fp32"}]},
    "pipeline": {"type": "pytorch"},
}
json.dump(meta, open(os.path.join(a.out_dir, "contract_meta.json"), "w"), indent=1)
print(os.path.join(a.out_dir, "contract_meta.json"))
