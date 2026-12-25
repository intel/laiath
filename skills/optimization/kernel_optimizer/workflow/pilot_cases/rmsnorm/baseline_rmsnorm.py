# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm reference implementation -- the Input Contract's baseline.callable.

Plain PyTorch, matches flashinfer_bench's Definition.reference convention
(a top-level `run` function). This is the naive/eager path benchmark_agent
reproduces as the workflow's ORIGINAL baseline -- expected to sit far below
this box's peak memory bandwidth (~105 GB/s) since it issues two separate
kernel launches (reduce, then normalize+scale) with no fusion.
"""
import torch


def run(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return (weight * hidden_states.to(input_dtype))
