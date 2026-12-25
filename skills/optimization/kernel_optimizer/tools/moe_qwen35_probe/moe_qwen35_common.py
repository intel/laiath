# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Shared reference/data-generation module for the Qwen3.5-35B-A3B MoE fusion
3-way ULT (llm-scaler ESIMD monolithic vs vllm-xpu-kernels standard
FusedMoEExpertsModular vs a shape-specialized sycl-tla implementation).

Single source of truth for logical weights, FP8 quantization, sparse
routing, the two physical weight layouts, and the FP32 reference forward.
Every per-repo test/bench script does:

    import sys
    sys.path.insert(0, "<KO_ROOT>/tools/moe_qwen35_probe")
    import moe_qwen35_common as common

This is the one place to fix if the reference math or a layout transform is
ever wrong -- do not re-derive any of this logic locally in a repo's test
file.

Shape (fixed -- Qwen3.5-35B-A3B, TP=2 simulated, do not parametrize away):
  H       = hidden_size                       = 2048
  I_LOCAL = intermediate_size (post-TP2 split) = 256
  E       = n_routed_experts                  = 256
  TOP_K   = top_k                             = 8
  M       = num_tokens (batch)                = 2 (swept 1..8 in later work)
  activation = SiLU (real SwiGLU-style, matching actual Qwen3.5). NOTE: an
    earlier version of this module pinned activation to gelu_tanh because
    the FIRST op tested (`moe_forward_full_fp8_grouped`) only has a
    GELU-tanh kernel variant (`moe_up_fp8_grouped_gelu_tanh_kernel`). Once
    the task moved to `moe_forward_full`/`moe_forward_full_v2` (which
    include shared-expert support and internal router topk), the relevant
    up-kernel (`moe_up_routed_e4m3_kernel`, confirmed by reading
    csrc/moe_batch/moe.sycl directly, not assumed) uses real SiLU -- so
    this is no longer a deliberate deviation, both implementations now use
    the real activation.

Weight layout convention ("logical" == llm-scaler's own native "vllm layout",
chosen as canonical because it needs zero transform for implementation 1):
  gate_w : [E, I_LOCAL, H]  fp32, pre-quant
  up_w   : [E, I_LOCAL, H]  fp32, pre-quant
  down_w : [E, H, I_LOCAL]  fp32, pre-quant

custom_esimd_kernels_vllm.moe_ops.{moe_forward_full, moe_forward_full_v2} want:
  gate_up_weight : [E, 2*I_LOCAL, H]  == cat([gate_w, up_w], dim=1), NO transpose
  down_weight    : [E, H, I_LOCAL]    == down_w directly, NO transpose
  logits         : [M, E] fp16 -- RAW router logits, NOT precomputed topk!
    routing (full softmax over all E experts -> top_k select -> renormalize
    top_k to sum 1) happens INSIDE these ops -- confirmed exact formula by
    reading csrc/moe_batch/moe_topk.h directly.
  moe_forward_full: designed for M=1 (decode); moe_forward_full_v2: designed
    for M>1 (prefill) -- no runtime batch-size assertion in either (confirmed
    by reading both C++ impls), the difference is purely which internal
    kernel sequence executes (down_finalize fused vs gate_precompute+
    down_shared+accumulate split), matching a code comment explicitly
    explaining v1 has "~8us/token overhead at BSZ>1" from the fused variant.

Shared-expert weights (num_shared_experts=1, confirmed as the only value
used anywhere in this codebase's own tests/benchmarks -- DeepSeek/Qwen3-Next
convention): NO leading expert dim (flat 2D, unlike the per-expert-indexed
routed weights):
  shared_gate_w, shared_up_w : [I_LOCAL, H]  fp32, pre-quant (same layout
    convention as one "row" of the routed gate_w/up_w)
  shared_down_w               : [H, I_LOCAL] fp32, pre-quant
  shared_gate_weight           : [1, H] fp16, NOT quantized (matches
    `ReplicatedLinear` in the real vLLM integration, confirmed by reading
    llm-scaler's own test_moe_forward_full_fp8_block.py's reference: `(x @
    shared_gate_weight.t())` in fp16/fp32, no FP8 anywhere in this path)

Shared-expert combination formula (confirmed from llm-scaler's own
test_moe_forward_full_fp8_block.py reference implementation -- the standard
DeepSeek/Qwen3-Next-style pattern, also present in llm-scaler's vLLM
integration patch under `shared_expert_gate`/`shared_expert`):
  gate_v = sigmoid(x @ shared_gate_weight.T)          # scalar per token
  shared_out = silu(x @ shared_gate_w.T) * (x @ shared_up_w.T) @ shared_down_w.T
  final = routed_sum + gate_v * shared_out

vllm_xpu_kernels.fused_moe_interface.XpuFusedMoe wants (routed-expert part
only -- it has NO shared-expert concept at all, confirmed by reading
fused_moe_interface.py in full; the shared-expert path for implementation 2
is composed in Python around `.apply()` using vllm-xpu-kernels' own
registered `fp8_gemm_w8a16` op, matching this same combination formula):
  w13 : [E, H, 2*I_LOCAL]  == gate_up_weight.transpose(-1, -2).contiguous()
  w2  : [E, I_LOCAL, H]    == down_w.transpose(-1, -2).contiguous()

Both kernels' per-tensor FP8 weight scale is [E] float32, one scalar per
expert (confirmed by reading TORCH_CHECK/assert code in both repos, not
assumed -- see docs/plan for exact line refs). Shared-expert scale is the
same convention with E=1 (shape [1]).
"""
import os
import time
import statistics

import torch

# Manually-built (bypassing setuptools, see build_manual/build.sh's header
# comment for why) .so location for implementation 1's two extensions.
# Built with oneAPI 2026.1 (libsycl.so.9), matching the vllm_xpu_sycltla
# conda env's torch build -- ALL THREE implementations run in that one env
# so the whole comparison uses a single, consistent oneAPI/torch/libsycl
# version (see memory: an earlier oneAPI-2025.3 build against a DIFFERENT
# env's torch, vllm_xpu/torch==2.10.0+xpu's bundled libsycl.so.8, also
# worked in isolation, but mixing oneAPI versions across implementations
# was explicitly rejected in favor of one unified toolchain).
IMPL1_SO_DIR = (
    os.path.expanduser("~/llm-scaler/vllm/custom-esimd-kernels-vllm/build_manual")
)


def load_impl1_ops(so_dir=IMPL1_SO_DIR):
    """Loads moe_ops.so + moe_int4_prefill_ops.so via torch.ops.load_library.
    Idempotent-ish (torch tolerates a double-load of the same library path).
    Must run in a process whose active oneAPI runtime matches these .so's
    (built against oneAPI 2025.3 / libsycl.so.8, matching vllm_xpu's torch)
    -- do NOT source oneAPI 2026.1 into LD_LIBRARY_PATH in the same process,
    that loads a second, ABI-incompatible libsycl.so.9 and kernel calls will
    crash (UR_RESULT_ERROR_UNINITIALIZED) or hang."""
    torch.ops.load_library(os.path.join(so_dir, "moe_ops.so"))
    torch.ops.load_library(os.path.join(so_dir, "moe_int4_prefill_ops.so"))

# ---------------------------------------------------------------------------
# Fixed shape constants
# ---------------------------------------------------------------------------
H = 2048
I_LOCAL = 256
E = 256
TOP_K = 8
M = 2
FP8_MAX = 448.0  # torch.float8_e4m3fn max finite magnitude

# Weight init uses fan-in-normalized std (1/sqrt(fan_in), standard MLP init)
# so that signal magnitude stays O(1) through all three sequential matmuls
# instead of decaying toward the fp16/fp8 noise floor -- gate/up's fan-in is
# H=2048, down's fan-in is I_LOCAL=256. Activations use std=1.0, matching a
# realistic post-norm hidden state (NOT the same small scale as the
# weights -- using 0.02 for both, as an earlier draft of this module did,
# compounds through 3 matmuls to ~1e-5 magnitude outputs, which sit right at
# the fp16-accumulation/FP8-quantization noise floor and make relative-error
# correctness checks meaningless). This also keeps both real kernels' fp16
# gate/up accumulator (`dpas<8,8,fp16,fp16,fp16,fp16>` in moe_fp8_grouped.h)
# comfortably inside range without pathological cancellation.
_GATE_UP_STD = 1.0 / (H ** 0.5)
_DOWN_STD = 1.0 / (I_LOCAL ** 0.5)
_ACT_STD = 1.0


# ---------------------------------------------------------------------------
# Weight / activation generation
# ---------------------------------------------------------------------------
def generate_logical_weights(seed=0, device="cpu", dtype=torch.float32):
    """Returns (gate_w, up_w, down_w) in the canonical logical layout
    described above, fp32 host tensors moved to `device`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    gate_w = torch.randn(E, I_LOCAL, H, generator=g, dtype=torch.float32) * _GATE_UP_STD
    up_w = torch.randn(E, I_LOCAL, H, generator=g, dtype=torch.float32) * _GATE_UP_STD
    down_w = torch.randn(E, H, I_LOCAL, generator=g, dtype=torch.float32) * _DOWN_STD
    return (
        gate_w.to(device=device, dtype=dtype),
        up_w.to(device=device, dtype=dtype),
        down_w.to(device=device, dtype=dtype),
    )


def generate_activations(seed=1, device="cpu", dtype=torch.float32, m=None):
    """Returns x: [m, H]. `m` defaults to the module-level M=2 decode shape;
    pass an explicit `m` for the batch-size sweep (M=3..8)."""
    m = M if m is None else m
    g = torch.Generator(device="cpu").manual_seed(seed + 999)
    x = torch.randn(m, H, generator=g, dtype=torch.float32) * _ACT_STD
    return x.to(device=device, dtype=dtype)


def generate_router_logits(seed=0, device="cpu", m=None, dtype=torch.float16):
    """Returns raw router logits [m, E] fp16 -- for moe_forward_full /
    moe_forward_full_v2, which do routing (softmax+topk+renorm) INTERNALLY,
    unlike moe_forward_full_fp8_grouped which took precomputed topk_ids/
    topk_weights. `m` defaults to the module-level M=2 shape."""
    m = M if m is None else m
    g = torch.Generator(device="cpu").manual_seed(seed + 54321)
    logits = torch.randn(m, E, generator=g, dtype=torch.float32) * 0.4
    return logits.to(device=device, dtype=dtype)


def route_from_logits(logits, top_k=None):
    """Replicates moe_topk.h's EXACT routing formula (confirmed by reading
    csrc/moe_batch/moe_topk.h directly): full softmax over ALL experts, then
    top_k selection, then renormalize the top_k probabilities to sum to 1.
    Returns (topk_ids[m,top_k] int64, topk_weights[m,top_k] fp32) -- this is
    the ground-truth routing any correctness reference must reproduce when
    testing ops that route internally from raw logits."""
    top_k = TOP_K if top_k is None else top_k
    probs = torch.softmax(logits.to(torch.float32), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_ids.to(torch.int64), topk_weights.to(torch.float32)


def generate_shared_expert_weights(seed=2, device="cpu", dtype=torch.float32):
    """Returns (shared_gate_w, shared_up_w, shared_down_w) -- num_shared_experts=1
    (the only value used anywhere in llm-scaler's own tests/benchmarks,
    matching the DeepSeek/Qwen3-Next convention), so these are FLAT 2D
    tensors with NO leading expert dim (unlike the routed gate_w/up_w/down_w):
      shared_gate_w, shared_up_w : [I_LOCAL, H]  fp32, pre-quant
      shared_down_w              : [H, I_LOCAL]  fp32, pre-quant
    Same fan-in-normalized init std as the routed weights."""
    g = torch.Generator(device="cpu").manual_seed(seed + 7)
    shared_gate_w = torch.randn(I_LOCAL, H, generator=g, dtype=torch.float32) * _GATE_UP_STD
    shared_up_w = torch.randn(I_LOCAL, H, generator=g, dtype=torch.float32) * _GATE_UP_STD
    shared_down_w = torch.randn(H, I_LOCAL, generator=g, dtype=torch.float32) * _DOWN_STD
    return (
        shared_gate_w.to(device=device, dtype=dtype),
        shared_up_w.to(device=device, dtype=dtype),
        shared_down_w.to(device=device, dtype=dtype),
    )


def generate_shared_expert_gate_weight(seed=3, device="cpu", dtype=torch.float16):
    """Returns shared_expert_gate_weight: [1, H] fp16, NOT FP8-quantized --
    matches `ReplicatedLinear` in the real vLLM integration (confirmed via
    llm-scaler's own test_moe_forward_full_fp8_block.py reference: `x @
    shared_gate.t()` computed directly in fp16/fp32, no dequant step)."""
    g = torch.Generator(device="cpu").manual_seed(seed + 11)
    w = torch.randn(1, H, generator=g, dtype=torch.float32) * 0.1
    return w.to(device=device, dtype=dtype)


def quantize_fp8_gate_up_joint_flat(gate_w, up_w):
    """Flat-2D (no leading expert dim) version of quantize_fp8_gate_up_joint,
    for the shared expert's gate/up weights (num_shared_experts=1). Returns
    (gate_fp8, up_fp8, scale) where scale is a 0-dim (scalar) float32 tensor
    -- shape [1] once unsqueezed by the caller for the op's `Tensor` arg."""
    gate_fp8, up_fp8, scale = quantize_fp8_gate_up_joint(gate_w.unsqueeze(0), up_w.unsqueeze(0))
    return gate_fp8.squeeze(0), up_fp8.squeeze(0), scale


def quantize_fp8_per_tensor_flat(w):
    """Flat-2D version of quantize_fp8_per_tensor for the shared expert's
    down weight (num_shared_experts=1, no leading expert dim)."""
    w_fp8, scale = quantize_fp8_per_tensor(w.unsqueeze(0))
    return w_fp8.squeeze(0), scale


def generate_sparse_routing(seed=0, device="cpu", m=None):
    """Returns (topk_ids[m,TOP_K] int64, topk_weights[m,TOP_K] fp32,
    normalized to sum to 1 per row). Each row picks TOP_K DISTINCT experts
    via randperm -- at E=256, TOP_K=8 this naturally gives a sparse
    decode-shape routing distribution: at most m*TOP_K distinct experts (out
    of 256) get any token at all, and none gets more than 1 per row (do not
    use a scheme that spreads tokens across all 256 experts, that is not
    this shape's real routing pattern). `m` defaults to the module-level
    M=2 decode shape; pass an explicit `m` for the batch-size sweep."""
    m = M if m is None else m
    g = torch.Generator(device="cpu").manual_seed(seed + 12345)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOP_K] for _ in range(m)])
    raw_w = torch.rand(m, TOP_K, generator=g, dtype=torch.float32) * 0.5 + 0.5
    weights = raw_w / raw_w.sum(dim=-1, keepdim=True)
    return ids.to(device=device, dtype=torch.int64), weights.to(device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# FP8 per-tensor (per-expert-scalar) quantization
# ---------------------------------------------------------------------------
def quantize_fp8_per_tensor(w):
    """w: [E, N, K] fp32 -> (w_fp8: [E,N,K] float8_e4m3fn, scale: [E] float32).

    Per-expert max-abs scaling so that w / scale fits within FP8_MAX. This
    matches the "[E] one scalar per expert" convention both kernels assert.
    """
    e_dim = w.shape[0]
    absmax = w.reshape(e_dim, -1).abs().amax(dim=1).clamp_min(1e-8)
    scale = (absmax / FP8_MAX).to(torch.float32)
    w_scaled = w / scale.view(e_dim, *([1] * (w.dim() - 1)))
    w_fp8 = w_scaled.to(torch.float8_e4m3fn)
    return w_fp8.contiguous(), scale.contiguous()


def dequantize_fp8_per_tensor(w_fp8, scale):
    e_dim = w_fp8.shape[0]
    return w_fp8.to(torch.float32) * scale.view(e_dim, *([1] * (w_fp8.dim() - 1)))


def quantize_fp8_gate_up_joint(gate_w, up_w):
    """gate_w, up_w: [E, I_LOCAL, H] fp32 -> (gate_fp8, up_fp8, scale[E]).

    Both kernels store gate+up as ONE concatenated weight tensor per expert
    (gate_up_weight [E,2I,H] / w13 [E,H,2I]) with a SINGLE per-expert scalar
    scale -- quantizing gate_w and up_w independently (two different scales)
    would silently produce a wrong gate_up_weight the moment they're
    concatenated (the kernel has no way to know two different scales were
    used for the two halves). Must derive one shared per-expert scale from
    the combined absmax of both halves.
    """
    e_dim = gate_w.shape[0]
    combined = torch.cat([gate_w, up_w], dim=1)  # [E, 2I, H]
    absmax = combined.reshape(e_dim, -1).abs().amax(dim=1).clamp_min(1e-8)
    scale = (absmax / FP8_MAX).to(torch.float32)
    scale_view = scale.view(e_dim, 1, 1)
    gate_fp8 = (gate_w / scale_view).to(torch.float8_e4m3fn).contiguous()
    up_fp8 = (up_w / scale_view).to(torch.float8_e4m3fn).contiguous()
    return gate_fp8, up_fp8, scale.contiguous()


# ---------------------------------------------------------------------------
# Layout transforms (single direction of truth: logical -> physical)
# ---------------------------------------------------------------------------
def to_llmscaler_gate_up(gate_w_fp8, up_w_fp8):
    """[E,I,H] + [E,I,H] -> gate_up_weight [E,2I,H] (concat on dim1, NO transpose)."""
    return torch.cat([gate_w_fp8, up_w_fp8], dim=1).contiguous()


def to_llmscaler_down(down_w_fp8):
    """[E,H,I] -> down_weight [E,H,I] (identity, NO transpose)."""
    return down_w_fp8.contiguous()


def to_vllmxpu_w13(gate_up_weight):
    """[E,2I,H] -> w13 [E,H,2I] via transpose(-1,-2)."""
    return gate_up_weight.transpose(-1, -2).contiguous()


def to_vllmxpu_w2(down_weight):
    """[E,H,I] -> w2 [E,I,H] via transpose(-1,-2)."""
    return down_weight.transpose(-1, -2).contiguous()


# --- moe_forward_full / moe_forward_full_v2 family --------------------------------
# NOTE: these ops use DIFFERENT storage layouts from the *_fp8_grouped ops above
# (confirmed by reading the kernel indexing in moe.sycl directly, not assumed):
def to_llmscaler_full_gate_up(gate_w_fp8, up_w_fp8):
    """[E,I,H]+[E,I,H] -> [E,H,2I]. moe_up_routed_e4m3_kernel's 2D access is
    (width=two_inter, height=hidden) with gate cols [0,I) and up cols [I,2I):
    W[e][k][j<inter]=gate[j][k], W[e][k][inter+j]=up[j][k] -> transposed logical."""
    return torch.cat([gate_w_fp8, up_w_fp8], dim=1).transpose(1, 2).contiguous()


def to_llmscaler_full_down(down_w_fp8):
    """[E,H,I] -> [E,I,H]. moe_down_routed_e4m3_kernel indexes
    down_weight[e][k in inter][j in hidden] (NOT the vllm-layout kernel)."""
    return down_w_fp8.transpose(1, 2).contiguous()


def to_llmscaler_full_shared_gate_up(gate_w_fp8, up_w_fp8):
    """[I,H]+[I,H] -> [2I,H]. moe_up_shared_e4m3_kernel reads gate at rows
    [0,I) and up at rows [I,2I) of an UNtransposed [2I,H] matrix (gw=row*H)."""
    return torch.cat([gate_w_fp8, up_w_fp8], dim=0).contiguous()


def to_llmscaler_full_shared_down(down_w_fp8):
    """[H,I] -> [H,I] identity. moe_down_shared_e4m3_kernel indexes
    shared_down_weight[j in hidden][k in inter] directly (NO transpose --
    unlike the ROUTED down weight, which IS transposed)."""
    return down_w_fp8.contiguous()


def to_vllmxpu_shared_w13(gate_w_fp8, up_w_fp8):
    """[I,H]+[I,H] -> [H,2I] fp8 weight for fp8_gemm_w8a16 (weight arg is
    [K,N] with out = x @ W): out gate/up cols [0,I)/[I,2I) -> transpose."""
    return torch.cat([gate_w_fp8, up_w_fp8], dim=0).t().contiguous()


def to_vllmxpu_shared_w2(down_w_fp8):
    """[H,I] -> [I,H] fp8 weight for fp8_gemm_w8a16 (weight arg is [K,N])."""
    return down_w_fp8.t().contiguous()


# ---------------------------------------------------------------------------
# Weight bundles (impl1 / impl2) -- same logical weights, same seeds, same
# quantization; only the storage layout differs per implementation.
# ---------------------------------------------------------------------------
def _full_weight_bundle_refs(seed=0):
    """The shared fp32 logical weights + quantized pieces both impl bundles
    are derived from (single quantization pass, shared by all impls).

    Returns TWO reference bundles:
      refs:        the pre-quantization fp32 logical weights (documents the
                   source of truth; NOT suitable as the correctness reference --
                   see refs_dequant below)
      refs_dequant: the fp32 DEQUANTIZED weights exactly as the kernels receive
                   them (fp8 tensors x their scales, in logical orientation).
                   Correctness tests must use THIS bundle: per-tensor e4m3
                   quantization at the Qwen3.5 shape carries an inherent ~2.4%
                   (median, per-dot-product) relative error vs the fp32 logical
                   weights (~4.8% at the output) -- that noise is a property of
                   the fp8 operator contract, not a kernel bug, so comparing a
                   kernel against pre-quant weights fails at rtol=1e-2 for
                   reasons that have nothing to do with kernel correctness."""
    gate_w, up_w, down_w = generate_logical_weights(seed=seed)
    s_gate_w, s_up_w, s_down_w = generate_shared_expert_weights(seed=2)
    gate_vec = generate_shared_expert_gate_weight(seed=3)
    gate_fp8, up_fp8, gu_scale = quantize_fp8_gate_up_joint(gate_w, up_w)
    down_fp8, down_scale = quantize_fp8_per_tensor(down_w)
    s_gate_fp8, s_up_fp8, s_gu_scale = quantize_fp8_gate_up_joint_flat(s_gate_w, s_up_w)
    s_down_fp8, s_down_scale = quantize_fp8_per_tensor_flat(s_down_w)
    e = gate_w.shape[0]
    refs_dequant = dict(
        gate_w=gate_fp8.to(torch.float32) * gu_scale.view(e, 1, 1),
        up_w=up_fp8.to(torch.float32) * gu_scale.view(e, 1, 1),
        down_w=down_fp8.to(torch.float32) * down_scale.view(e, 1, 1),
        shared_gate_w=s_gate_fp8.to(torch.float32) * s_gu_scale,
        shared_up_w=s_up_fp8.to(torch.float32) * s_gu_scale,
        shared_down_w=s_down_fp8.to(torch.float32) * s_down_scale,
        shared_gate_vec=gate_vec,
    )
    refs = dict(gate_w=gate_w, up_w=up_w, down_w=down_w,
                shared_gate_w=s_gate_w, shared_up_w=s_up_w,
                shared_down_w=s_down_w, shared_gate_vec=gate_vec)
    return (gate_fp8, up_fp8, gu_scale, down_fp8, down_scale,
            s_gate_fp8, s_up_fp8, s_gu_scale, s_down_fp8, s_down_scale,
            gate_vec, refs, refs_dequant)


def build_impl1_full_weights(seed=0, device="xpu:0"):
    """impl1 (moe_forward_full / moe_forward_full_v2) weight bundle, packed in
    the exact storage layouts the ESIMD kernels index (confirmed by reading
    moe.sycl), and left as float8_e4m3fn TYPED tensors -- the op gates its FP8
    decoder on `gate_up_weight.scalar_type() == at::kFloat8_e4m3fn`, so passing
    a uint8 view would silently select the e5m2 path (wrong math, no error)."""
    (gate_fp8, up_fp8, gu_scale, down_fp8, down_scale,
     s_gate_fp8, s_up_fp8, s_gu_scale, s_down_fp8, s_down_scale,
     gate_vec, refs, refs_dequant) = _full_weight_bundle_refs(seed)
    return dict(
        gate_up_weight=to_llmscaler_full_gate_up(gate_fp8, up_fp8).to(device),
        gate_up_scale=gu_scale.to(device),
        shared_gate_up_weight=to_llmscaler_full_shared_gate_up(s_gate_fp8, s_up_fp8).to(device),
        shared_gate_up_scale=s_gu_scale.to(device),
        down_weight=to_llmscaler_full_down(down_fp8).to(device),
        down_scale=down_scale.to(device),
        shared_down_weight=to_llmscaler_full_shared_down(s_down_fp8).to(device),
        shared_down_scale=s_down_scale.to(device),
        shared_gate_vec=gate_vec.to(device),
        ref=refs,               # pre-quant logical (documentation only)
        ref_dequant=refs_dequant,  # USE THIS for correctness comparisons
    )


def build_impl2_full_weights(seed=0, device="xpu:0"):
    """impl2 (vllm-xpu-kernels) weight bundle: same logical weights / seeds /
    quantization as build_impl1_full_weights, packed for the standard interface
    -- routed w13/w2 for XpuFusedMoe, shared weights as fp8_gemm_w8a16 [K,N]
    fp8 operands with their per-tensor scalar scales."""
    (gate_fp8, up_fp8, gu_scale, down_fp8, down_scale,
     s_gate_fp8, s_up_fp8, s_gu_scale, s_down_fp8, s_down_scale,
     gate_vec, refs, refs_dequant) = _full_weight_bundle_refs(seed)
    return dict(
        w13=to_vllmxpu_w13(to_llmscaler_gate_up(gate_fp8, up_fp8)).to(device),
        w13_scales=gu_scale.to(device),
        w2=to_vllmxpu_w2(to_llmscaler_down(down_fp8)).to(device),
        w2_scales=down_scale.to(device),
        shared_w13=to_vllmxpu_shared_w13(s_gate_fp8, s_up_fp8).to(device),
        shared_w13_scale=s_gu_scale.to(device),
        shared_w2=to_vllmxpu_shared_w2(s_down_fp8).to(device),
        shared_w2_scale=s_down_scale.to(device),
        shared_gate_vec=gate_vec.to(device),
        ref=refs,               # pre-quant logical (documentation only)
        ref_dequant=refs_dequant,  # USE THIS for correctness comparisons
    )


# ---------------------------------------------------------------------------
# FP32 reference forward (ground truth for all 3 implementations)
# ---------------------------------------------------------------------------
def gelu_tanh(x):
    c0 = 0.7978845608028654  # sqrt(2/pi)
    c1 = 0.044715
    return 0.5 * x * (1.0 + torch.tanh(c0 * (x + c1 * x ** 3)))


def silu(x):
    return x * torch.sigmoid(x)


def fp32_reference_forward(x, gate_w, up_w, down_w, topk_ids, topk_weights):
    """
    x: [M, H] fp32 (dequantized/full-precision activations)
    gate_w, up_w: [E, I_LOCAL, H] fp32 (dequantized, logical layout)
    down_w: [E, H, I_LOCAL] fp32 (dequantized, logical layout)
    topk_ids: [M, TOP_K] int64
    topk_weights: [M, TOP_K] fp32, normalized per row
    returns: [M, H] fp32

    Per-route math matches the ESIMD kernel's own formula exactly
    (moe_fp8_grouped.h: res = gelu_tanh(gate) * up), just in fp32 and
    without the routing indirection (expert_offsets/expert_tokens) any
    kernel uses internally -- this makes it an independent ground truth,
    not just a restatement of one kernel's own bookkeeping.
    """
    x = x.to(torch.float32)
    gate_w = gate_w.to(torch.float32)
    up_w = up_w.to(torch.float32)
    down_w = down_w.to(torch.float32)
    m_n, h_n = x.shape
    top_k = topk_ids.shape[1]
    out = torch.zeros(m_n, h_n, dtype=torch.float32, device=x.device)
    for m in range(m_n):
        for k in range(top_k):
            e = int(topk_ids[m, k].item())
            wgt = topk_weights[m, k]
            xv = x[m]
            gate = xv @ gate_w[e].t()
            up = xv @ up_w[e].t()
            inter = gelu_tanh(gate) * up
            down = inter @ down_w[e].t()
            out[m] = out[m] + wgt * down
    return out


def fp32_reference_forward_shared(x, logits, gate_w, up_w, down_w,
                                  shared_gate_w, shared_up_w, shared_down_w,
                                  shared_gate_vec_w, top_k=None):
    """
    Ground truth for moe_forward_full / moe_forward_full_v2 (impl1) and for
    impl2's routed+shared composition, all computed in fp32.

    x:                 [M, H] full-precision activations
    logits:            [M, E] RAW router logits -- routing is done HERE via
                       route_from_logits (softmax over all E + topk + renorm,
                       matching moe_topk.h), because these ops route internally
    gate_w, up_w:      [E, I_LOCAL, H] logical (dequantized)
    down_w:            [E, H, I_LOCAL] logical (dequantized)
    shared_gate_w:     [I_LOCAL, H] logical (dequantized)
    shared_up_w:       [I_LOCAL, H] logical (dequantized)
    shared_down_w:     [H, I_LOCAL] logical (dequantized)
    shared_gate_vec_w: [1, H] fp16 (NOT fp8-quantized -- ReplicatedLinear)
    returns:           [M, H] fp32

    Math (cross-checked against llm-scaler's own test_moe_forward_full_fp8_block.py
    reference and the ESIMD kernels' SiLU activation):
      routed: out += w * (silu(x@Wg.t()) * (x@Wu.t())) @ Wd.t()
      shared: out += sigmoid(x @ gate_vec.t())
                    * ((silu(x@Wg.t()) * (x@Wu.t())) @ Wd.t())
    """
    top_k = TOP_K if top_k is None else top_k
    topk_ids, topk_weights = route_from_logits(logits, top_k)
    x = x.to(torch.float32)
    gate_w = gate_w.to(torch.float32)
    up_w = up_w.to(torch.float32)
    down_w = down_w.to(torch.float32)
    shared_gate_w = shared_gate_w.to(torch.float32)
    shared_up_w = shared_up_w.to(torch.float32)
    shared_down_w = shared_down_w.to(torch.float32)
    m_n, h_n = x.shape
    out = torch.zeros(m_n, h_n, dtype=torch.float32, device=x.device)
    for m in range(m_n):
        for k in range(top_k):
            e = int(topk_ids[m, k].item())
            wgt = topk_weights[m, k]
            gate = x[m] @ gate_w[e].t()
            up = x[m] @ up_w[e].t()
            inter = silu(gate) * up
            out[m] = out[m] + wgt * (inter @ down_w[e].t())
    # Shared expert (num_shared_experts=1 everywhere in llm-scaler): the gate
    # is a per-token SCALAR sigmoid (not silu) on an unquantized [1,H] weight.
    gate_v = torch.sigmoid(x @ shared_gate_vec_w.to(torch.float32).t())  # [M,1]
    sg = x @ shared_gate_w.t()
    su = x @ shared_up_w.t()
    sinter = silu(sg) * su
    out = out + gate_v * (sinter @ shared_down_w.t())
    return out


def compare_to_reference(output, reference, rtol=1e-2, atol=1e-2, label=""):
    """Returns (passed: bool, max_rel_err: float, mean_rel_err: float) and
    prints a one-line summary. Does not raise -- caller decides what to do
    with a failed comparison (per the task: no perf number for a failing impl)."""
    out_f = output.to(torch.float32).cpu()
    ref_f = reference.to(torch.float32).cpu()
    abs_err = (out_f - ref_f).abs()
    rel_err = abs_err / ref_f.abs().clamp_min(1e-6)
    max_rel = rel_err.max().item()
    mean_rel = rel_err.mean().item()
    try:
        torch.testing.assert_close(out_f, ref_f, rtol=rtol, atol=atol)
        passed = True
    except AssertionError:
        passed = False
    print(
        f"[{label}] correctness: {'PASS' if passed else 'FAIL'} "
        f"max_rel_err={max_rel:.4e} mean_rel_err={mean_rel:.4e} "
        f"(rtol={rtol}, atol={atol})"
    )
    return passed, max_rel, mean_rel


# ---------------------------------------------------------------------------
# Benchmark helpers (shared methodology across all 3 repos' bench scripts)
# ---------------------------------------------------------------------------
class RotatingBuffers:
    """Round-robins through N independently-allocated copies of each named
    buffer, to defeat the "same buffer stays hot in cache/TLB every
    iteration" artifact the task's methodology explicitly warns about.

    Usage:
        rb = RotatingBuffers(n=48)
        rb.add("x", lambda: torch.randn(M, H, device=dev, dtype=torch.float16))
        ...
        for i in range(iters):
            bufs = rb.next()
            fn(bufs["x"], ...)
    """

    def __init__(self, n=48):
        self.n = n
        self._factories = {}
        self._pools = {}
        self._i = 0

    def add(self, name, factory):
        self._factories[name] = factory
        self._pools[name] = [factory() for _ in range(self.n)]

    def next(self):
        idx = self._i % self.n
        self._i += 1
        return {name: pool[idx] for name, pool in self._pools.items()}


def _sync_all_xpu():
    """torch.xpu.synchronize() with NO device arg syncs only
    torch.xpu.current_device() (the ambient default, almost always 0) --
    NOT necessarily the device tensors actually live on. Under the
    ZE_AFFINITY_MASK=<card> + DEV="xpu"/"xpu:0" convention this is a no-op
    distinction (only one device is visible, so current_device()==0 IS the
    real target). But under the DEV="xpu:3" (no mask) convention -- all 4
    devices visible, current_device() stays 0 while the actual work runs on
    device 3 -- torch.xpu.synchronize() silently waits on an IDLE device
    and returns almost immediately, understating host_mean (confirmed by
    direct measurement: ~170us reported vs ~197us true for the same call,
    a real, non-trivial gap, not a rounding difference). Always sync every
    visible device so this is correct under either convention."""
    for d in range(torch.xpu.device_count()):
        torch.xpu.synchronize(d)


def bench_host_wallclock(fn, warmup=20, iters=1000, sync_fn=None):
    """Steady-state host-observed throughput in microseconds/iteration.

    CRITICAL: does NOT synchronize between iterations. An earlier version of
    this helper synced before+after every single call
    (sync -> perf_counter -> fn() -> sync -> perf_counter), which forces the
    host to wait on the SYCL queue after every iteration -- this serializes
    what should be an async, pipelined queue of back-to-back kernel
    submissions, and the per-call sync's own overhead/jitter becomes a large
    (and highly variable -- driver/queue-drain state, not kernel work)
    fraction of the "measured" time. That earlier version produced a
    nonsensical result (host time appearing FASTER than device-only time,
    and huge p99 device outliers hundreds of us above p50) -- both are
    symptoms of sync-per-iteration overhead, not real kernel behavior.

    Correct methodology: enqueue all `iters` calls back-to-back with zero
    host waits in between, synchronize exactly ONCE at the end, and divide
    total wall-clock by iteration count. Returns (mean_us_per_iter,
    total_us, iters) -- NOT a p50/p99 distribution, since without a
    per-iteration sync there is no way to attribute a wall-clock delta to
    any single iteration (see bench_device_event for how to still get a
    genuine per-iteration distribution without per-iteration host syncs)."""
    if sync_fn is None:
        sync_fn = _sync_all_xpu
    for _ in range(warmup):
        fn()
    sync_fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync_fn()
    total_us = (time.perf_counter() - t0) * 1e6
    return total_us / iters, total_us, iters


def bench_device_event(fn, warmup=20, iters=30):
    """Per-iteration device-side kernel execution time in microseconds,
    measured as the SUM of each call's actual kernel `device_time` entries
    from torch.profiler (raw `prof.events()`, not `key_averages()` -- see
    count_xpu_kernel_submits's docstring for why key_averages() undercounts
    when two calls share a kernel signature).

    NOT `torch.xpu.Event()` start/end pairs. An earlier version of this
    helper used Event pairs recorded back-to-back with a single trailing
    sync (no per-iteration host wait) -- that removed the sync-jitter bug,
    but a DIFFERENT, more fundamental problem remained: creating a fresh
    `torch.xpu.Event(enable_timing=True)` + `.record()` around every
    iteration has real, substantial overhead of its own that inflates the
    measured interval -- confirmed by cross-checking against the
    profiler's own ground-truth per-kernel device_time sum for the exact
    same call (114.4us) against Event-pair "dev_mean" (252.7us, ~2.2x
    inflated) and even at only 50 un-recycled Event pairs (198.1us, already
    ~1.7x inflated -- so it is not simply "too many accumulated events",
    the per-call overhead is real and roughly constant-ish per call).
    `host_mean` from bench_host_wallclock (no event instrumentation at all)
    matched the profiler ground truth closely (110.6us vs 114.4us) and is
    the trustworthy end-to-end number; this profiler-sum method is the
    trustworthy device-only number. `iters` defaults low (30, not
    1000) because each iteration here runs inside its own `profile()`
    context (which does its own internal bookkeeping/sync on exit) --
    this method is for an accurate device-time DISTRIBUTION, not a
    max-throughput loop; use bench_host_wallclock for that.

    Returns (p50_us, p99_us, mean_us, samples_us)."""
    from torch.profiler import profile, ProfilerActivity

    for _ in range(warmup):
        fn()
    _sync_all_xpu()
    samples = []
    for _ in range(iters):
        _sync_all_xpu()
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            fn()
            _sync_all_xpu()
        samples.append(sum(e.device_time for e in prof.events() if e.device_time > 0))
    samples.sort()
    p50 = statistics.median(samples)
    p99 = samples[min(len(samples) - 1, int(0.99 * len(samples)))]
    mean = sum(samples) / len(samples)
    return p50, p99, mean, samples


def bench_device_profiler_total(fn, warmup=20, iters=1000):
    """Mean device kernel time per iteration in microseconds, measured over
    the SAME steady-state loop shape as bench_host_wallclock: 20 warmup calls,
    then ONE torch.profiler pass around all `iters` back-to-back calls with no
    per-iteration sync, then a single trailing sync. mean = sum(every kernel's
    device_time) / iters.

    This is the device-side answer to the user's methodology requirement ("20
    warmup + 1000 iters, no queue wait per kernel/loop, wait once at the end,
    report the MEAN after warmup") that bench_device_event cannot satisfy at
    1000 iters (it wraps each iteration in its own profile() context, which is
    far too slow at 1000 and syncs per call). Raw prof.events() again, not
    key_averages() (see count_xpu_kernel_submits for the undercount reason).

    Returns (mean_us_per_iter, total_device_us, iters)."""
    from torch.profiler import profile, ProfilerActivity

    for _ in range(warmup):
        fn()
    _sync_all_xpu()
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        for _ in range(iters):
            fn()
    _sync_all_xpu()
    total_us = sum(e.device_time for e in prof.events() if getattr(e, "device_time", 0) > 0)
    return total_us / iters, total_us, iters


def print_perf_row(label, host_mean, dev_mean, kcount, kcount_theory):
    """One compact line per measured configuration: mean host wall-clock and
    mean device kernel time (both over the 20-warmup + 1000-iter steady-state
    loop, NO p50/p99 -- the user explicitly wants the post-warmup MEAN, not
    percentiles), plus measured vs theoretical kernel submits per call."""
    ratio = (host_mean / dev_mean) if dev_mean else float("nan")
    ok = "OK" if kcount == kcount_theory else f"MISMATCH theory={kcount_theory}"
    print(
        f"{label:<48s} host_mean={host_mean:9.2f}us dev_mean={dev_mean:9.2f}us "
        f"host/dev={ratio:4.2f}x kernels={kcount}({ok})"
    )


def count_xpu_kernel_submits(fn, iters=5, return_names=False):
    """Runs fn() `iters` times under torch.profiler with the XPU activity,
    and returns the median number of distinct device kernel LAUNCHES (not
    kernel signatures) observed per call.

    Must use `prof.events()` (the raw per-invocation event list), NOT
    `prof.key_averages()` -- key_averages() aggregates by kernel template
    signature, which silently MERGES two separate launches of the same
    kernel (e.g. a grouped-GEMM's gemm1 and gemm2 calls, which share the
    identical `MoE::GemmCuteName<...>` instantiation) into a single row.
    Confirmed by direct comparison during this ULT: key_averages() reported
    6 rows for vllm-xpu-kernels' XpuFusedMoe.apply() where prof.events()
    correctly showed 7 distinct launches (2 separate GemmCuteName calls,
    not 1) -- using key_averages() would have UNDERCOUNTED every
    implementation that calls the same kernel twice."""
    from torch.profiler import profile, ProfilerActivity

    counts = []
    last_names = []
    for _ in range(iters):
        _sync_all_xpu()
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            fn()
            _sync_all_xpu()
        events = [e for e in prof.events() if getattr(e, "device_time", 0) > 0]
        counts.append(len(events))
        last_names = [e.key for e in events]
    counts.sort()
    median = counts[len(counts) // 2]
    if return_names:
        return median, counts, last_names
    return median, counts


def print_result_row(label, host_mean, dev_mean, dev_p50, dev_p99, kcount, kcount_theory):
    match = "OK" if kcount == kcount_theory else "MISMATCH"
    print(
        f"{label:40s} host_mean={host_mean:9.2f}us "
        f"dev_mean={dev_mean:9.2f}us dev_p50={dev_p50:9.2f}us dev_p99={dev_p99:9.2f}us "
        f"kernels={kcount}(theory={kcount_theory}, {match})"
    )
