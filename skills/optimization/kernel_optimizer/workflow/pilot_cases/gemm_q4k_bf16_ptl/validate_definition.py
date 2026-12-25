# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json, sys
sys.path.insert(0, r"<WORK_DIR>/flashinfer-bench")
from flashinfer_bench.data import Definition
p = r"~/.cache/flashinfer_bench/dataset/definitions/gemm/gemm_q4k_bf16_soa.json"
d = Definition.model_validate(json.load(open(p)))
print("Definition OK:", d.name, "| op_type:", d.op_type)
print("axes:", {k: (v.value if hasattr(v, "value") else "var") for k, v in d.axes.items()})
print("inputs:", {k: (v.shape, v.dtype) for k, v in d.inputs.items()})
print("outputs:", {k: (v.shape, v.dtype) for k, v in d.outputs.items()})
print("reference run() present:", "def run" in d.reference)
