# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Q4K-SOA BF16 GEMM reference implementation -- the Input Contract's
baseline.callable.

Dequantizes a Q4_K super-block-quantized weight (GGUF-style, SOA buffers --
each tensor in its own buffer, per the pilot's validated convention) into
BF16, then computes the dense GEMM. Every call pays the full op cost
(dequant + matmul): this is the honest baseline for a GGUF-served model
(weights are consumed quantized every forward pass), and the one the
optimized ESIMD candidate must beat.

Convention (validated in the q4k campaign, see
workflow/pilot_cases/laiath_dspark_matvec_q4k/verify_q4k_errors.py):
  - Weight W is [n_rows=17408, n_cols=5120], K-contiguous per row.
  - Each 256-weight super-block (BPR = n_cols/256 = 20 per row) holds:
      qs[n, b, 0:128]  uint8 -- 4-bit nibbles, 4 chunks of 32 bytes:
        chunk c low nibbles  -> weights [64c .. 64c+32)
        chunk c high nibbles -> weights [64c+32 .. 64c+64)
      scales[n, b, 0:12] uint8 -- 8 group scales + 8 group mins, 6-bit each:
        sc[0:4] = s[0:4]&63 ; mn[0:4] = s[4:8]&63
        sc[4:8] = (s[8:12]&0x0F) | ((s[0:4]>>6)<<4)
        mn[4:8] = (s[8:12]>>4)  | ((s[4:8]>>6)<<4)
      d[n, b]    fp16 -- block scale
      dmin[n, b] fp16 -- block min
  - Dequant: w = q * (d * sc[g]) - dmin * mn[g], g = weight_idx // 32.
  - out[m, n] = sum_k input[m, k] * W[n, k]  -> bf16 [M, N].

Args (all torch tensors, device-agnostic):
  input_bf16 : bf16 [M, K]
  qs         : uint8 [N, BPR, 128]
  scales     : uint8 [N, BPR, 12]
  d          : fp16 [N, BPR]
  dmin       : fp16 [N, BPR]
Returns:
  bf16 [M, N]
"""
import torch


def run(input_bf16: torch.Tensor, qs: torch.Tensor, scales: torch.Tensor,
        d: torch.Tensor, dmin: torch.Tensor) -> torch.Tensor:
    n_rows, bpr, _ = qs.shape
    k = input_bf16.shape[-1]

    s = scales.to(torch.int32)                       # [N, BPR, 12]
    sc = torch.zeros(n_rows, bpr, 8, dtype=torch.int32, device=qs.device)
    mn = torch.zeros_like(sc)
    sc[..., 0:4] = s[..., 0:4] & 63
    mn[..., 0:4] = s[..., 4:8] & 63
    sc[..., 4:8] = (s[..., 8:12] & 0x0F) | ((s[..., 0:4] >> 6) << 4)
    mn[..., 4:8] = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)

    qs4 = qs.reshape(n_rows, bpr, 4, 32)             # 4 chunks x 32 bytes
    lo = (qs4 & 0x0F).to(torch.int32)
    hi = ((qs4 >> 4) & 0x0F).to(torch.int32)
    q = torch.cat([lo, hi], dim=-1).reshape(n_rows, bpr, 256)  # [N, BPR, 256]

    sc_g = sc.unsqueeze(-1).expand(n_rows, bpr, 8, 32).reshape(n_rows, bpr, 256)
    mn_g = mn.unsqueeze(-1).expand(n_rows, bpr, 8, 32).reshape(n_rows, bpr, 256)

    d_f32 = d.to(torch.float32).unsqueeze(-1)        # [N, BPR, 1]
    dmin_f32 = dmin.to(torch.float32).unsqueeze(-1)

    w_f32 = q.to(torch.float32) * (d_f32 * sc_g) - dmin_f32 * mn_g   # [N, BPR, 256]
    w_bf16 = w_f32.reshape(n_rows, k).to(torch.bfloat16)            # [N, K]

    return input_bf16 @ w_bf16.t()                   # [M, N] bf16
