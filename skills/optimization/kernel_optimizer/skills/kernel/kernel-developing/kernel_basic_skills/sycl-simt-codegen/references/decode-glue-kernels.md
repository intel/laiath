# Decode glue kernels in SYCL: fused q/k norm + RoPE, split-K reduce occupancy, launch overhead

Source: `csrc/xpu/sycl/qkv_split_norm_rope.cpp`, `csrc/xpu/attn/xe_2/{kernel/paged_decode_kernel.hpp,
collective/reduce_splitk_scheduler.hpp}` (copied in
[`../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/`](../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/README.md)), Gemma4 26B TP2 decode measurements (2026-10).

## 1. qkv split + RMSNorm + RoPE in one kernel

One SG per (token, head); each lane owns D/16 contiguous channels; RMS via `reduce_over_group`; round the
normed value to T **before** RoPE (unfused order). The RoPE partner channel sits in the same register slot
of lane `± half/EPL` → fetch with `select_from_group`, no SLM. Supports interleaved/sectioned MRoPE and an
optional gate copy. Gemma 26B TP2 B1: −0.77 ms graph-off, −0.02 ms graph-on (ranges overlap) — such glue
fusions mostly pay in eager mode.

## 2. Split-K reduce: tile head_dim to fill the GPU

The paged-decode split-K reduction had only `num_heads_q * batch` WGs (e.g. 8). Multiply grid dim 0 by
`num_hd_tiles` so each WG reduces one head_dim segment (ceil_div + clamp); only tile 0 writes LSE.
−0.24 ms graph-on / −0.22 ms graph-off (ranges overlap); global-layer reduce ~41–47 µs/layer vs local 2.6–2.8 µs.
Put the scheduler in a paged-decode-only header — touching the shared one rebuilt ~630 files.

## 3. Launch overhead

`syclex::nd_launch` / enqueue functions without creating `sycl::event`: ~4 µs less host time per launch
than `queue::parallel_for` — relevant only for launch-bound (eager or partially captured) paths.

## 4. Larger fusions can regress under graphs

Gemma graph-on: dense + routed in one grid +0.71 ms; norm+add+norm +0.40 ms; norm+router+top-k +0.26 ms.
Graph capture already removes launch cost, so fusion must win on device time alone.

## 5. A/B trap: cold vs warm AOT/JIT cache

Same switches, cold vs warm cache: graph-off 18.12 vs 16.73 ms, graph-on 10.35 vs 11.23 ms — larger than
many kernel gains. Run every arm from the same cache state (private cache root, all cold or all warm).
