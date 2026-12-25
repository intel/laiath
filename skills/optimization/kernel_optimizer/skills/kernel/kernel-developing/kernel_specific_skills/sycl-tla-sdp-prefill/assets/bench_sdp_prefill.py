# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prefill SDP benchmark + correctness (BF16, B1, H=7:7 by default, contiguous BLHD).
Usage: bench_sdp_prefill.py <kind> <head_dim> <causal 0|1> L [L ...]      (env H=<heads>, DEV=<xpu index>)
  kind: omnix:/path/to/cute_h3x_<name>.so  (this skill's kernel, built by build.sh)
        | vllm        (vllm-xpu-kernels flash_attn_varlen_func, non-paged; env VLLM_XPU_KERNELS_DIR)
        | torch_sdpa  (F.scaled_dot_product_attention; oneDNN micro_sdpa on BMG for Lq==Lkv)
Spec methodology (XPU events, 2 alternating buffers, retained outputs), set_device(0).
Causal TOPS counts useful work only: 4*H*D*L*(L+1)/2."""
import statistics, sys, time
import torch
import torch.nn.functional as F

import os
DEV_IDX = int(os.environ.get("DEV", "0"))
torch.xpu.set_device(DEV_IDX)   # also the queue omni's original wrapper would pick; keep tensors on the current device
DEV = torch.device(f"xpu:{DEV_IDX}")
H = int(os.environ.get("H", "7"))
kind, D, CAUSAL = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
SCALE = D ** -0.5
if kind.startswith("omnix:"):
    so = kind.split(":", 1)[1]
    torch.ops.load_library(so)
    _op = getattr(torch.ops, os.path.basename(so).split(".")[0]).sdp
    def op(q, k, v): return _op(q, k, v, CAUSAL)
elif kind == "vllm":
    sys.path.insert(0, os.environ.get("VLLM_XPU_KERNELS_DIR", ""))
    from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func
    _cu = {}
    def op(q, k, v):
        L = q.shape[1]
        cu = _cu.setdefault(L, torch.tensor([0, L], dtype=torch.int32, device=DEV))
        return flash_attn_varlen_func(q[0], k[0], v[0], L, cu, L, cu_seqlens_k=cu,
                                      softmax_scale=SCALE, causal=CAUSAL)
elif kind == "torch_sdpa":
    def op(q, k, v):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                              dropout_p=0.0, is_causal=CAUSAL, scale=SCALE)
else:
    raise SystemExit(kind)

def to_blhd(o, L):
    if kind == "vllm": return o.reshape(1, L, H, D)
    if kind == "torch_sdpa": return o.transpose(1, 2)
    return o

from torch.profiler import profile, ProfilerActivity
x = torch.randn(1, 1024, H, D, device=DEV, dtype=torch.bfloat16)
with profile(activities=[ProfilerActivity.XPU]) as prof:
    op(x, x, x); torch.xpu.synchronize()
names = {e.name for e in prof.events() if getattr(e, "device_time", 0) > 0}
print("DISPATCH", sorted(n[:70] for n in names), flush=True)

for L in map(int, sys.argv[4:]):
    g = torch.Generator(device=DEV).manual_seed(0)
    bufs = [tuple(torch.randn((1, L, H, D), device=DEV, dtype=torch.bfloat16, generator=g) for _ in range(3))
            for _ in range(2)]
    q, k, v = bufs[0]
    out = to_blhd(op(q, k, v), L); torch.xpu.synchronize()
    rows = [0, 1, 255, 256, L // 3, 2 * L // 3, L - 2, L - 1]
    # reference on CPU in fp64 (the XPU fp32 matvec path returned garbage for some L, e.g. causal L=4000)
    ref = torch.empty(len(rows), H, D, dtype=torch.float64)
    kf, vf = k[0].cpu().double(), v[0].cpu().double()
    for i, r in enumerate(rows):
        n = r + 1 if CAUSAL else L
        qr = q[0, r].cpu().double()
        for h in range(H):
            p = torch.softmax((kf[:n, h] @ qr[h]) * SCALE, dim=0)
            ref[i, h] = p @ vf[:n, h]
    got = out[0, rows].cpu().double()
    max_abs = (got - ref).abs().max().item()
    finite = bool(torch.isfinite(out).all().item())
    del out, kf, vf, ref, got
    keep = [None, None]
    for i in range(5): keep[i % 2] = op(*bufs[i % 2])
    torch.xpu.synchronize()
    n = 8 if L > 100000 else 15
    s = []
    t0 = time.time()
    for i in range(n):
        a = torch.xpu.Event(enable_timing=True); b = torch.xpu.Event(enable_timing=True)
        a.record(); keep[i % 2] = op(*bufs[i % 2]); b.record(); b.synchronize()
        s.append(a.elapsed_time(b))
    t1 = time.time()
    med = statistics.median(s)
    flops = 4 * H * D * (L * (L + 1) / 2 if CAUSAL else L * L)
    tops = flops / (med / 1e3) / 1e12
    print(f"RESULT kernel={kind} D={D} causal={int(CAUSAL)} L={L} median_ms={med:.3f} min_ms={min(s):.3f} "
          f"max_ms={max(s):.3f} tops={tops:.3f} max_abs={max_abs:.3e} finite={finite} t0={t0:.3f} t1={t1:.3f}", flush=True)
    del bufs, q, k, v, keep
    torch.xpu.empty_cache()
