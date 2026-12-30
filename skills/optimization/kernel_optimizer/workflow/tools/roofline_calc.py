#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Deterministic roofline calculator + ROI classifier for director_agent.

Usage:
    python roofline_calc.py <input_contract.json> <hw_numbers.json>
    python roofline_calc.py --rescale <roofline.json> <measured_clock_mhz>
    python roofline_calc.py <input_contract.json> <hw_numbers.json> --sync-stages N
    python roofline_calc.py --tier <roofline.json> <optimized_ms> [--sync-count N] [--roofline-ms X]

Prints one JSON object to stdout:
    {"ai": ..., "ridge_point": ..., "roofline_ms": ...,
     "compute_ms": ..., "compute_ms_xmx": ..., "compute_ms_xve": ...,
     "memory_ms": ..., "bound": "compute"|"memory",
     "kernel_roofline_roi": {"category": ..., "low_min_pct": ..., "mid_min_pct": ...,
                             "table_category": ..., "table_low_min_pct": ..., "table_mid_min_pct": ...,
                             "latency_floor": {"us_per_sync": 5.0, "sync_stages": N, "floor_ms": ..., "applied": ...}},
     "lite_mode_fit": {"simple": ..., "dominance_ratio": ..., "bound": ..., "rule": ...},
     "inputs_used": {...}}

<input_contract.json> is an Input Contract envelope's `meta`
(workflow/contracts/input_contract.schema.json). <hw_numbers.json> supplies
this platform's measured peaks (see skills/roofline/SKILL.md for the schema):
    {"xve_tflops": <fp16 XVE peak at locked clock>,
     "xmx_tflops": <fp16 XMX peak at locked clock>,
     "bw_gbps": <measured bandwidth, clock-independent>,
     "precision_scale": {"fp32": 0.5, "int8": 2.0},  // relative to fp16/bf16
     "nominal_clock_mhz": <clock the two peaks were measured at>,  // optional
     "measured_clock_mhz": <clock seen during the timed run>}      // optional

Two roofline denominators (skills/roofline/SKILL.md "Locked vs measured clock"):
  roofline_nominal   the peaks as given (the HW skill's locked-clock figure);
                     identical to the top-level roofline_ms / compute_ms.
  roofline_measured  compute peaks scaled by measured_clock_mhz /
                     nominal_clock_mhz, bandwidth NOT scaled (it is
                     clock-independent). When the clock is locked and holds,
                     the two coincide. Present only when both clocks are known.
`--rescale` recomputes roofline_measured for an existing roofline.json at a
new measured clock (verify_agent: once per node, with the act_freq median
sampled during that node's timed loop) and prints it as one JSON object.

This is deliberately script-driven (no LLM arithmetic) so the same contract +
hw_numbers always produces the same roofline. The `kernel_roofline_roi` object is
report-only telemetry (see skills/roofline/SKILL.md) -- design_agent must never read this
file or reason about it; it exists purely so a human (via generate_report.py)
can judge how much headroom a given attempt tree realistically has left.

Known v1 simplifications (documented, not hidden):
  - FLOPs for matmul-shaped kernels are inferred from io_buffers shapes via a
    best-effort M/N/K heuristic (the Input Contract has no explicit
    axes/M-N-K field yet). EXCEPTION: op_kinds listed in
    ATTENTION_DECODE_OP_KINDS use kernel.axes explicitly instead (see
    compute_attention_decode_hybrid_flops) -- these kernels' cost depends on
    a hidden context_len axis no io_buffers shape carries, and their K/V
    arrive sub-byte-packed across several buffers, so infer_mnk's generic
    2-input/1-output heuristic cannot represent them. This path also uses a
    *generalized* effective M for the XMX gate (m_eff = seq_q * group_size
    for GQA attention, not the naive per-query-head seq_q) -- see that
    function's docstring and skills/roofline/SKILL.md for the general
    principle behind this, applicable beyond this one op_kind.
  - Non-matmul (and small-M matmul, M<4 -- DPAS is inefficient below that,
    see dpas-operand-patterns) FLOPs are estimated via a hand-modeled per-op_kind
    formula (OP_KIND_FORMULAS below), not a generic simulator. Unknown
    op_kinds fall back to a flat heuristic, tagged "fallback_generic" in the
    output so the estimate's provenance is visible.
  - Bytes = sum of every declared input_bins/output_bins shape*dtype-width,
    EXCEPT entries explicitly tagged `"intermediate": true` (new, optional,
    default false -- existing contracts without the tag are unaffected).
  - XMX-side precision scaling for non-fp16/bf16 dtypes was not measured this
    pass; those cases fall back to the XVE-side scaled peak instead.
"""
import json
import re
import sys

DTYPE_BYTES = {
    "fp32": 4, "float32": 4, "float": 4,
    "fp16": 2, "float16": 2, "half": 2, "bf16": 2, "bfloat16": 2,
    "fp8": 1, "int8": 1, "uint8": 1,
    "float8_e4m3fn": 1, "float8_e5m2": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "e4m3": 1, "e5m2": 1,
    "int32": 4, "int64": 8,
    "int4": 0.5, "uint4": 0.5, "fp4": 0.5,
}

MATMUL_KEYWORDS = ("gemm", "matmul", "mm", "attention", "sdp", "dpas", "conv", "linear")
# NOTE: "gemv" is deliberately NOT in MATMUL_KEYWORDS -- it gets its own
# hybrid branch (compute_gemv_flops) because infer_mnk's A/B/C matmul reading
# cannot represent quantized GEMV buffer layouts (weights arrive
# sub-byte-packed across several buffers). Routing "gemv" through
# MATMUL_KEYWORDS would silently fall to the elementwise fallback with
# mac_ops_per_elem=0 -- the exact misclassification that made a Q4_K
# multi-row GEMV look "extreme_mem_bound_50x" (now "extreme_mem_bound_100x"
# / "1000x" bands) with compute_ms ~ 0.
GEMV_DEQUANT_OPS_PER_WEIGHT_ELEM = 3  # nibble-unpack + scale-mul + min-sub, "other" ops
NONLINEAR_KEYWORDS = ("softmax", "exp", "gelu", "silu", "relu", "layernorm", "rmsnorm", "norm", "sigmoid", "tanh")

# Op-counting rule (user-specified): a fused multiply-add ("mac") counts as
# 1 op; a nonlinear unit (exp/rsqrt/sigmoid/tanh/softmax-style transcendental)
# counts as 10 ops; anything else (compare/select/cast/plain add or mul that
# doesn't fuse, reduction adds, etc.) counts as 2 ops. Each registry entry is
# a per-OUTPUT-ELEMENT tuple (mac_ops, nonlinear_ops, other_ops), hand-derived
# from the op's actual arithmetic -- these are estimates, not measurements,
# same spirit as the matmul M/N/K heuristic below.
OP_KIND_FORMULAS = {
    # RMSNorm: square (mac, amortized per elem) + normalize-by-rms (mac) +
    # weight scale (mac) + one rsqrt (nonlinear, amortized across the
    # reduction row rather than per-element, folded into the per-elem count
    # here since verify/report track per-output-element cost uniformly).
    "rmsnorm": (3, 1, 0),
    # LayerNorm: mean-subtract (mac) + square (mac) + normalize (mac) +
    # weight scale + bias add (other) + one rsqrt (nonlinear).
    "layernorm": (3, 1, 1),
    # Softmax: exp (nonlinear) + divide-by-sum (mac-ish, counted as mac).
    "softmax": (1, 1, 1),
    "gelu": (0, 1, 0),
    "silu": (0, 1, 0),
    "sigmoid": (0, 1, 0),
    "tanh": (0, 1, 0),
    "relu": (0, 0, 1),
    "add": (1, 0, 0),
    "mul": (1, 0, 0),
    "elementwise": (1, 0, 1),
}


def primary_dtype(dtype):
    """A module contract may describe mixed precision in free text
    ('bf16 activations / fp8_e4m3 weights / fp32 state'). Use the first known
    dtype token (the activation dtype by convention) for byte widths and peaks."""
    key = str(dtype).lower().strip()
    if key in DTYPE_BYTES:
        return key
    import re
    for tok in re.split(r"[^a-z0-9_]+", key):
        if tok in DTYPE_BYTES:
            return tok
        base = tok.split("_")[0]
        if base in DTYPE_BYTES:
            return base
    return key


def dtype_bytes(dtype):
    key = primary_dtype(dtype)
    if key not in DTYPE_BYTES:
        raise ValueError(f"Unknown dtype for byte-width calc: {dtype!r}")
    return DTYPE_BYTES[key]


def precision_scale(dtype, scales):
    key = primary_dtype(dtype)
    if key in ("fp16", "float16", "half", "bf16", "bfloat16"):
        return 1.0
    if key in ("fp32", "float32", "float"):
        return scales.get("fp32", 0.5)
    if key in ("int8", "uint8", "fp8"):
        return scales.get("int8", 2.0)
    return 1.0


def xmx_peak(dtype, hw):
    """XMX peak for dtype. hw["xmx_scale"] (optional) gives the XMX rate of
    other types relative to fp16, e.g. {"fp8": 2, "fp4": 4, "int8": 1} on a
    part with native fp8/fp4 DPAS. None = no XMX path known for this dtype."""
    key = primary_dtype(dtype)
    if key in ("fp16", "float16", "half", "bf16", "bfloat16"):
        return hw["xmx_tflops"]
    scale = hw.get("xmx_scale", {}).get(key)
    return hw["xmx_tflops"] * scale if scale else None


def infer_mnk(io_buffers):
    """Best-effort M/N/K inference from declared buffer shapes.

    Assumes (if there are >=2 input_bins and >=1 output_bins): input_bins[0]
    is A[..., M, K], input_bins[1] is B[..., K, N] or B[..., N, K], and
    output_bins[0] is C[..., M, N]. Falls back to (None, None, None) if the
    shapes don't support this reading -- callers must treat that as
    "not a matmul-shaped kernel" regardless of name.
    """
    inputs = io_buffers.get("input_bins", [])
    outputs = io_buffers.get("output_bins", [])
    if len(inputs) < 2 or len(outputs) < 1:
        return None, None, None
    a_shape = inputs[0]["shape"]
    b_shape = inputs[1]["shape"]
    c_shape = outputs[0]["shape"]
    if len(a_shape) < 2 or len(b_shape) < 2 or len(c_shape) < 2:
        return None, None, None
    m, k_a = a_shape[-2], a_shape[-1]
    n_c = c_shape[-1]
    # B may be [K,N] or [N,K] (transposed) -- accept either as long as one
    # dim matches k_a.
    if b_shape[-2] == k_a:
        k_b, n_b = b_shape[-2], b_shape[-1]
    elif b_shape[-1] == k_a:
        n_b, k_b = b_shape[-2], b_shape[-1]
    else:
        return None, None, None
    if n_b != n_c:
        return None, None, None
    return m, n_c, k_a


def infer_gemv_shape(io_buffers):
    """Best-effort (m_rows, n_rows, n_cols) inference for GEMV buffer layouts.

    Quantized GGUF GEMV buffers do NOT fit infer_mnk's A/B/C matmul reading
    (weights arrive sub-byte-packed across several buffers, with a hidden
    ncols axis that appears in none of their shapes directly). This reads the
    canonical LAIATH layout instead: n_rows from a uint8 rank-3 weight buffer
    (d/dmin/scales/qs all carry it as shape[0]); m and ncols from the
    activation input's own [m, ncols] shape (format-agnostic -- no GGUF
    byte-per-elem knowledge needed); the output [nrows, m] is the cross-check.
    Returns (None, None, None) when the layout doesn't support this reading.
    """
    inputs = io_buffers.get("input_bins", [])
    outputs = io_buffers.get("output_bins", [])
    if not inputs or not outputs:
        return None, None, None
    nrows = None
    act = None
    for entry in inputs:
        shape = entry["shape"]
        dt = entry.get("dtype", "").lower()
        if dt in ("uint8", "int8") and len(shape) == 3:
            nrows = shape[0]  # every quant buffer's leading dim is nrows
        elif dt not in ("uint8", "int8") and len(shape) == 2 and act is None:
            act = shape      # the [m, ncols] activation tile
    if nrows is None or act is None:
        return None, None, None
    m, ncols = act
    for entry in outputs:
        o = entry["shape"]
        # Output may be [nrows, m] OR [m, nrows] -- the production multi-row
        # GEMV writes acc[n*M_TILE + mj] = C[mj, n], i.e. [m, nrows].
        if len(o) >= 2 and ((o[0] == nrows and o[1] == m) or (o[0] == m and o[1] == nrows)):
            return m, nrows, ncols
    return None, None, None


def compute_gemv_flops(contract, hw):
    """Hybrid FLOPs/roofline model for dense/quantized GEMV (op_kind 'gemv').

    y[nrows, m] = dequant_dot(W[nrows, ncols], act[m, ncols]) -- the
    multi-row M shape LAIATH's quant_matvec_bf16in_kq_m dispatches (Q8_0 /
    Q4_K / Q5_K / Q6_K GGUF formats). Two additive terms, each priced against
    its own roofline, shapes from kernel.axes when present else io_buffers
    (returns None and lets the caller fall back to the generic model when
    neither is available):

    - MAC term: nrows x m x ncols MACs = 2*... flops. When m_eff = m >= 4
      (the DPAS gate -- production switches multi-row GEMV to dpas<8,8> at
      m >= 6), price it against XMX for bf16/fp16 dtype; below the gate,
      against the XVE-scaled peak. This is the same generalized-M rule the
      attention-decode hybrid documents: the m rows share one weight tile,
      so they legally batch into one larger-M matmul without changing any
      result.
    - Dequant term: per weight element, nibble-unpack + scale-mul + min-sub
      ~= GEMV_DEQUANT_OPS_PER_WEIGHT_ELEM "other" ops (priced 2 flops each,
      XVE-side -- the decode runs once per weight element and fans across
      the m rows, the multi-M ideal).
    """
    kernel = contract["kernel"]
    axes = kernel.get("axes") or {}
    m = axes.get("m")
    nrows = axes.get("n_rows") or axes.get("nrows")
    ncols = axes.get("n_cols") or axes.get("ncols")
    inferred = False
    if m is None or nrows is None or ncols is None:
        m, nrows, ncols = infer_gemv_shape(contract["io_buffers"])
        inferred = True
    if m is None or nrows is None or ncols is None:
        return None

    dtype = contract["precision"]["dtype"]
    scales = hw.get("precision_scale", {})
    xve_peak = hw["xve_tflops"] * precision_scale(dtype, scales)

    mac_flops = 2.0 * nrows * m * ncols
    dequant_flops = nrows * ncols * GEMV_DEQUANT_OPS_PER_WEIGHT_ELEM * 2.0
    flops_total = mac_flops + dequant_flops

    xmx_ms = 0.0
    if m >= 4 and xmx_peak(dtype, hw):
        xmx_ms = mac_flops / (xmx_peak(dtype, hw) * 1e12) * 1000.0
    # XVE side: dequant always; the MAC term too when it did not go to XMX.
    # XMX and XVE overlap within one kernel -- compute_ms = max of the two.
    xve_ms = (mac_flops if xmx_ms == 0.0 else 0.0) / (xve_peak * 1e12) * 1000.0
    xve_ms += dequant_flops / (xve_peak * 1e12) * 1000.0

    detail = {
        "op_kind_formula_used": "gemv_hybrid",
        "gemv_mnk": {"m": m, "nrows": nrows, "ncols": ncols},
        "gemv_shape_inferred_from_buffers": inferred,
        "xmx_gate_m": m,
        "mac_flops": mac_flops,
        "dequant_flops": dequant_flops,
        "xve_macother_peak_tflops_used": xve_peak,
    }
    if xmx_ms > 0.0:
        detail["xmx_peak_tflops_used"] = xmx_peak(dtype, hw)
    return flops_total, xmx_ms, xve_ms, max(xmx_ms, xve_ms), detail


def total_bytes(io_buffers):
    """Sum shape*dtype-width over every declared buffer, excluding any entry
    explicitly tagged `"intermediate": true` (scratch/workspace buffers that
    never actually round-trip to/from memory in a well-fused kernel)."""
    total = 0.0
    for entry in io_buffers.get("input_bins", []) + io_buffers.get("output_bins", []):
        if entry.get("intermediate"):
            continue
        n = 1
        for d in entry["shape"]:
            n *= d
        total += n * dtype_bytes(entry["dtype"])
    return total


def total_output_elements(io_buffers):
    total = 0
    for entry in io_buffers.get("output_bins", []):
        n = 1
        for d in entry["shape"]:
            n *= d
        total += n
    return total


def resolve_op_formula(contract):
    """Returns (mac_ops, nonlinear_ops, other_ops, formula_name) per output
    element, looked up by op_kind first, then a keyword match on
    op_kind/combination, then the generic fallback."""
    op_kind = (contract["kernel"].get("op_kind") or "").lower()
    if op_kind in OP_KIND_FORMULAS:
        mac, nl, other = OP_KIND_FORMULAS[op_kind]
        return mac, nl, other, op_kind

    names = list(contract["kernel"].get("combination", [])) + [op_kind]
    joined = " ".join(n.lower() for n in names if n)
    for key, formula in OP_KIND_FORMULAS.items():
        if key in joined:
            mac, nl, other = formula
            return mac, nl, other, key

    is_nonlinear_like = any(k in joined for k in NONLINEAR_KEYWORDS)
    if is_nonlinear_like:
        return 0, 1, 0, "fallback_generic_nonlinear"  # 1 nonlinear op/elem -> *10 below
    return 0, 0, 1, "fallback_generic_other"  # 1 other op/elem -> *2 below


ATTENTION_DECODE_OP_KINDS = {"sdp_decode_paged_quant", "sdp_decode", "sdp_paged_prefill", "sdp_prefill_quant"}


def compute_attention_decode_hybrid_flops(contract, hw):
    """Hybrid FLOPs/roofline model for attention kernels (op_kind in
    ATTENTION_DECODE_OP_KINDS). PAGE-AGNOSTIC: the formula reads kernel.axes
    only, never page layout; the registered flavors are `sdp_decode_paged_quant`
    (K3V4/TQ: adds FWHT-on-Q and K+V-dequant terms), `sdp_decode` (plain
    bf16 decode: attention + softmax only), and `sdp_paged_prefill`
    (plain fp16/bf16 prefill over a paged KV cache: no extra terms).
    infer_mnk's generic
    2-input/1-output matmul heuristic cannot represent this buffer layout
    (K/V arrive sub-byte-packed across many buffers, with a hidden
    context_len axis that appears in none of their shapes directly), so this
    prices four additive terms, each against its own correct roofline, using
    kernel.axes (required for these op_kinds -- see
    input_contract.schema.json) instead of io_buffers shapes.

    The decode flavors append Sq decoded tokens to the cached context
    (L_eff = L + Sq); a prefill's query tokens ARE the cached tokens, so
    L_eff = L there.

    Causal masking (`axes.is_causal`, default false when absent): scales
    the attention term and the softmax term by `causal_frac` (0.5 for the
    common square Sq==L_eff case; the general triangular fraction
    otherwise) -- NOT the FWHT or dequant terms, which cost the same
    regardless of how much of the score matrix is masked out. Getting
    `is_causal` wrong for a causal kernel inflates the compute floor ~2x
    (prices the full bidirectional matrix), which understates real headroom
    in the ROI classification below -- this was caught and fixed 2026-08-18
    after a real run's `hints` text baked in the uncorrected ~2x-too-high
    floor (confirmed via the run's own `trace/roofline.json`: `attn_flops`
    exactly matched the full non-causal count for a task whose own free-text
    description said "causal"). Matches the square/non-square convention of
    sdp-kernels/assets/sdp_perf_all.cpp's causal_pct calc.

    Generalized-M XMX gate (a general principle, not specific to this one
    kernel -- other op_kinds with a similar shape should apply it too): the
    M>=4 DPAS/XMX gate (see dpas-operand-patterns) is not literally "this one
    query's own row count" -- it is "how many independent query rows can be
    batched into one matmul instruction without changing the result". For
    GQA attention, the `group_size = n_q_heads / n_kv_heads` query heads that
    share one KV head all multiply against the *same* K/V data, so they can
    legally be batched into one larger-M matmul. The correct XMX gate uses
    `m_eff = seq_q * group_size`, NOT the naive per-query-head `seq_q` alone
    -- a query length of 3 looks below the M>=4 gate in isolation, but an
    8:1 GQA ratio pushes the batchable group to m_eff=24. This reflects the
    roofline ceiling's own definition (the theoretically-best-achievable
    implementation), independent of whether any given design_agent candidate
    actually performs this batching -- design_agent is never shown this
    number directly (see structural-direction-management's anti-conservatism
    rule). Any op_kind with a small per-item M but a provably-batchable
    shared dimension (a GQA head-group here, or any other reduction a
    candidate could legally fuse across without changing results) should use
    this batched effective M for its own XMX gate -- check for it explicitly
    per op_kind rather than defaulting to the naive per-item M.
    """
    axes = contract["kernel"]["axes"]
    B = axes["batch"]
    Sq = axes["seq_q"]
    Hq = axes["n_q_heads"]
    Hkv = axes["n_kv_heads"]
    D = axes["head_dim"]
    L = axes["context_len"]
    op_kind = (contract["kernel"].get("op_kind") or "").lower()
    group_size = Hq / Hkv
    # Decode flavors append the Sq decoded tokens to the cached context;
    # prefill's query tokens ARE the cached tokens, so L_eff = L there.
    is_prefill = op_kind in ("sdp_paged_prefill", "sdp_prefill_quant")
    L_eff = L if is_prefill else (L + Sq)

    dtype = contract["precision"]["dtype"]
    scales = hw.get("precision_scale", {})
    macother_peak = hw["xve_tflops"] * precision_scale(dtype, scales)

    # Terms 2/3 (FWHT-on-Q, K+V dequant) are quantized-decode costs only --
    # a plain bf16 decode / prefill has neither. Page layout never enters
    # any term.
    is_quant = contract["kernel"].get("op_kind", "").lower() == "sdp_decode_paged_quant"
    nl_peak = hw["xve_tflops"] * precision_scale("fp32", scales)

    detail = {}

    # Causal fraction: what portion of the (query, kv) score-matrix is
    # actually computed. Defaults to 1.0 (full/non-causal) when the contract
    # doesn't say -- a causal kernel MUST set axes.is_causal:true or its
    # compute floor is silently priced ~2x too high, inflating roofline_ms
    # and making the ROI classifier under-report real headroom.
    #
    # EXACT integer visibility (no square-case special branch needed):
    # query row j of the newest Sq tokens -- whether those tokens are the
    # cache itself (prefill, L_eff = L) or freshly appended on top of it
    # (decode, L_eff = L + Sq) -- sees L_eff - Sq + j + 1 keys, so
    #   visible_pairs  = Sq*(2*L_eff - Sq + 1)/2
    #   causal_frac    = (2*L_eff - Sq + 1) / (2*L_eff)
    # which is just-barely above the classic "half the matrix" estimate:
    # 0.5 + 1/(2*L_eff) when Sq == L_eff, 1 - (Sq-1)/(2*L_eff) generally
    # (the older (Sq*L - Sq^2/2)/(S_q*L) form omitted the self-row +1).
    is_causal = bool(axes.get("is_causal", False))
    if is_causal:
        causal_frac = max(0.0, (2.0 * L_eff - Sq + 1.0) / (2.0 * L_eff))
    else:
        causal_frac = 1.0
    detail["is_causal"] = is_causal
    detail["causal_frac"] = causal_frac

    # Term 1: QK^T + PV, matmul-like, gated on the generalized effective M;
    # causally scaled like the softmax term below.
    attn_flops = 4.0 * B * Sq * Hq * L_eff * D * causal_frac
    m_naive = Sq
    m_eff = Sq * group_size
    attn_on_xmx = m_eff >= 4
    # sdp_prefill_quant: QK and PV may run at different XMX rates (e.g. Sage:
    # fp8 / fp4 QK, fp8 or bf16 PV) -- price each half against its own peak.
    qk_dtype = axes.get("qk_dtype", dtype)
    pv_dtype = axes.get("pv_dtype", dtype)
    if attn_on_xmx and (qk_dtype != dtype or pv_dtype != dtype):
        pk_qk = xmx_peak(qk_dtype, hw) or hw["xve_tflops"] * precision_scale(qk_dtype, scales)
        pk_pv = xmx_peak(pv_dtype, hw) or hw["xve_tflops"] * precision_scale(pv_dtype, scales)
        attn_ms = (attn_flops / 2) / (pk_qk * 1e12) * 1000.0 + (attn_flops / 2) / (pk_pv * 1e12) * 1000.0
        detail["xmx_peak_tflops_used"] = attn_flops / (attn_ms * 1e9)
        detail["xmx_peak_qk_tflops"] = pk_qk
        detail["xmx_peak_pv_tflops"] = pk_pv
    elif attn_on_xmx:
        peak = xmx_peak(dtype, hw) or hw["xve_tflops"] * precision_scale(dtype, scales)
        attn_ms = attn_flops / (peak * 1e12) * 1000.0
        detail["xmx_peak_tflops_used"] = peak
    else:
        attn_ms = attn_flops / (macother_peak * 1e12) * 1000.0

    detail["xmx_gate_m_naive"] = m_naive
    detail["xmx_gate_m_eff"] = m_eff
    detail["xmx_gate_m"] = m_eff  # the generalized M is the gate that actually governs this kernel
    detail["attn_on_xmx"] = attn_on_xmx
    detail["attn_flops"] = attn_flops
    detail["attn_ms"] = attn_ms

    # Term 2: FWHT-on-Q -- once per (batch, query, q-head), NOT scaled by
    # context length (the fused-math shortcut's entire point).
    # Quantized flavor only (is_quant); 0 for plain sdp_decode.
    if is_quant:
        fwht_flops = 8.0 * B * Sq * Hq * D
        fwht_ms = fwht_flops / (macother_peak * 1e12) * 1000.0
    else:
        fwht_flops = 0.0
        fwht_ms = 0.0
    detail["fwht_flops"] = fwht_flops
    detail["fwht_ms"] = fwht_ms

    # Term 3: K+V dequant -- once per (batch, KV-token, KV-HEAD), scaled by
    # Hkv (not Hq), reflecting the GQA reuse this fused kernel exploits.
    # K: scale-mul (mac) + centroid lookup (other). V: scale-mul (mac) +
    # zero-add (other). Quantized flavor only (is_quant).
    if is_quant:
        dequant_items = B * L * Hkv * D
        dequant_mac_flops = dequant_items * 2.0 * 1.0    # K scale-mul + V scale-mul
        dequant_other_flops = dequant_items * 2.0 * 2.0  # K centroid lookup + V zero-add
        dequant_flops = dequant_mac_flops + dequant_other_flops
        dequant_ms = dequant_flops / (macother_peak * 1e12) * 1000.0
    else:
        dequant_flops = 0.0
        dequant_ms = 0.0
    detail["dequant_flops"] = dequant_flops
    detail["dequant_ms"] = dequant_ms

    # Term 4: softmax over L_eff, reusing the existing elementwise formula;
    # causally scaled -- fewer (query, kv) pairs need an exp/normalize when
    # most of the score matrix is masked out.
    sm_mac, sm_nl, sm_other = OP_KIND_FORMULAS["softmax"]
    sm_elems = B * Sq * Hq * L_eff * causal_frac
    sm_macother_flops = sm_elems * (sm_mac * 1.0 + sm_other * 2.0)
    sm_nl_flops = sm_elems * sm_nl * 10.0
    softmax_flops = sm_macother_flops + sm_nl_flops
    softmax_ms = sm_macother_flops / (macother_peak * 1e12) * 1000.0 + sm_nl_flops / (nl_peak * 1e12) * 1000.0
    detail["softmax_flops"] = softmax_flops
    detail["softmax_ms"] = softmax_ms

    # Term 5 (sdp_prefill_quant only): the quantization work a quantized
    # attention (SageAttention-class, FP8 FA with dynamic scales) adds on XVE,
    # counted with the same op rule (mac = 1, other = 2):
    #   Q / K / V quantization, per element of the quantized tensor:
    #     amax contribution (other) + scale multiply (mac) + convert (other)
    #     -> 1 mac + 2 other; per-group reciprocal / exponent work is amortized.
    #     `smooth_k` adds the K mean (reduction add, other) + subtract (other).
    #   P quantization, per (query, key) score (causally scaled):
    #     multiply by the P scale (mac) + convert fp32 -> qk/pv dtype (other);
    #     `p_dynamic_scale` adds the per-block P amax (other).
    # Priced at the dtype the math runs in: Q/K/V at the contract (input) dtype,
    # P at fp32 (P is the fp32 softmax output). Defaults: Q and K quantized when
    # qk_dtype differs from the input dtype, V and P when pv_dtype differs.
    quant_ms = 0.0
    quant_flops = 0.0
    if op_kind == "sdp_prefill_quant":
        q_on = bool(axes.get("quant_q", qk_dtype != dtype))
        k_on = bool(axes.get("quant_k", qk_dtype != dtype))
        v_on = bool(axes.get("quant_v", pv_dtype != dtype))
        p_on = bool(axes.get("quant_p", pv_dtype != dtype))
        n_q = B * Sq * Hq * D if q_on else 0.0
        n_k = B * L * Hkv * D if k_on else 0.0
        n_v = B * L * Hkv * D if v_on else 0.0
        qkv_mac = (n_q + n_k + n_v) * 1.0
        qkv_other = (n_q + n_k + n_v) * 2.0
        if axes.get("smooth_k", False):
            qkv_other += n_k * 2.0
        if axes.get("smooth_v", False):
            # V sequence mean (reduction add) + subtract, per V element; mean added
            # back once per output element
            qkv_other += B * L * Hkv * D * 2.0 + B * Sq * Hq * D * 1.0
        if axes.get("qk_rotation", False):
            # Hadamard rotation of Q and K over D (fused into the quantizer or
            # not): log2(D) butterfly add/sub stages (other) + one sign/normalize
            # multiply (mac) per element of Q and K
            stages = float(max(1, int(D).bit_length() - 1))
            n_rot = B * Sq * Hq * D + B * L * Hkv * D
            qkv_other += n_rot * stages
            qkv_mac += n_rot * 1.0
        qkv_flops = qkv_mac * 1.0 + qkv_other * 2.0
        p_elems = B * Sq * Hq * L_eff * causal_frac if p_on else 0.0
        p_other = 1.0 + (1.0 if axes.get("p_dynamic_scale", False) else 0.0)
        p_flops = p_elems * (1.0 * 1.0 + p_other * 2.0)
        fp32_peak = hw["xve_tflops"] * precision_scale("fp32", scales)
        quant_ms = qkv_flops / (macother_peak * 1e12) * 1000.0 + p_flops / (fp32_peak * 1e12) * 1000.0
        quant_flops = qkv_flops + p_flops
        detail["quant_qkv_flops"] = qkv_flops
        detail["quant_p_flops"] = p_flops
    detail["quant_flops"] = quant_flops
    detail["quant_ms"] = quant_ms

    detail["xve_macother_peak_tflops_used"] = macother_peak
    detail["xve_nonlinear_peak_tflops_used"] = nl_peak

    flops_total = attn_flops + fwht_flops + dequant_flops + softmax_flops + quant_flops
    xve_ms = fwht_ms + dequant_ms + softmax_ms + quant_ms + (0.0 if attn_on_xmx else attn_ms)
    xmx_ms = attn_ms if attn_on_xmx else 0.0
    compute_ms = max(xmx_ms, xve_ms)

    return flops_total, xmx_ms, xve_ms, compute_ms, detail


def compute_sparse_gather_sdp_flops(contract, hw):
    """Hybrid FLOPs/bytes model for token-level sparse SDP gather kernels
    (QSA/DSA family: per-query random token-block selections consumed by a
    chunk-prefill SDP -- the `qsa_sparse_sdp_chunk_prefill` pilot shape).
    Fires when op_kind == 'sdp' AND kernel.axes carries
    `tokens_selected_per_query`; infer_mnk cannot represent this layout
    (K/V are selected per query by an index matrix whose token-count axis
    appears nowhere in any buffer shape), so -- like the attention-decode
    hybrids above -- this prices from kernel.axes instead of buffer shapes:

      - BYTES (the bound): every query gathers its OWN selected tokens from
        BOTH K and V -- the actual streaming traffic, NOT the dense-declared
        K/V bin sizes (which would understate by ~40x here: the pilot's
        selected 2048 of 131072 tokens = 1.6% sparsity but the naive
        declared-bytes path prices only 377 MB of full-Q/idx/output bins and
        reported a fictional 0.64 ms floor). Selected-KV bytes =
        B * seq_q * tokens_selected_per_query * n_kv_heads * head_dim *
        dtype_width * 2(K,V); added to it are the genuinely-streaming
        sides: Q in, indices in, output out.
      - COMPUTE: QK^T + AV = 4 * B * seq_q * tokens * n_q_heads * head_dim
        FLOPs; heads-of-a-GQA-group batch onto the DPAS M-tile so the gate
        uses m_eff = group_size (dsa-qsa-sparse-attention §5), gated >= 4;
        softmax over the selected-token scores priced like Term 4 below.
    """
    axes = contract["kernel"]["axes"]
    B = axes["batch"]
    Sq = axes["seq_q"]
    Hq = axes["n_q_heads"]
    Hkv = axes["n_kv_heads"]
    D = axes["head_dim"]
    T = axes["tokens_selected_per_query"]

    dtype = contract["precision"]["dtype"]
    dtb = dtype_bytes(dtype)
    scales = hw.get("precision_scale", {})

    # --- BYTES: real streamed traffic -------------------------------------
    # Causal chunked prefill: query i of the last-Sq chunk sees only its
    # causal prefix (base = context_len - Sq, own row extends to base+i+1),
    # so for UNIFORM-RANDOM selections the expected gathered share of K/V is
    # vis_frac = 1 - Sq / (2*context_len) -- NOT 1.0 as in full/bidirectional
    # gathers, and NOT the bare square-case 0.5 either (that special value
    # falls out only when Sq == context_len). Non-causal contracts use 1.0.
    is_causal_sel = bool(axes.get("is_causal", False))
    Lfull = axes["context_len"]
    vis_frac = (1.0 - Sq / (2.0 * Lfull)) if (is_causal_sel and Lfull > 0) else 1.0
    if vis_frac < 0.0:
        vis_frac = 0.0
    sel_kv_bytes = B * Sq * T * Hkv * D * dtb * 2.0 * vis_frac   # K and V
    idx_elems = B * Sq * (T // 4)                              # 512 int32/query
    idx_bytes = idx_elems * dtype_bytes("int32")
    side_bins = total_bytes(contract["io_buffers"])
    # the declared k/v bins are the FULL dense caches; the gather never
    # streams them whole -- subtract them so only real traffic remains
    dense_kv_declared = B * axes["context_len"] * Hkv * D * dtb * 2.0
    q_out_io_bytes = side_bins - dense_kv_declared
    if q_out_io_bytes < 0:
        q_out_io_bytes = side_bins  # shapes unexpected; fall back safe
    bytes_total = sel_kv_bytes + idx_bytes + q_out_io_bytes

    # --- COMPUTE -----------------------------------------------------------
    group_size = Hq / Hkv
    m_eff = group_size                     # heads of one group share the M-tile
    on_xmx = m_eff >= 4 and _can_use_dpas(dtype)
    # same causal visibility scales the actually-performed matmul work --
    # unselected/masked token pairs cost no DPAS MACs in this family
    attn_flops = 4.0 * B * Sq * T * Hq * D * vis_frac
    xmx_ms = (attn_flops / ((xmx_peak(dtype, hw) or hw["xmx_tflops"]) * 1e12) * 1000.0) if on_xmx else 0.0
    sm_mac, sm_nl, sm_other = OP_KIND_FORMULAS["softmax"]
    sm_elems = B * Sq * Hq * T
    mac_other_peak = hw["xve_tflops"] * precision_scale(dtype, scales)
    nl_peak = hw["xve_tflops"] * precision_scale("fp32", scales)
    softmax_ms = (sm_elems * (sm_mac + sm_other * 2.0)) / (mac_other_peak * 1e12) * 1000.0 \
        + (sm_elems * sm_nl * 10.0) / (nl_peak * 1e12) * 1000.0
    xve_ms = softmax_ms + (attn_flops / (mac_other_peak * 1e12) * 1000.0 if not on_xmx else 0.0)

    flops_total = float(attn_flops + sm_elems * (sm_mac + sm_nl + sm_other))
    compute_ms = max(xmx_ms, xve_ms)
    detail = {
        "_authoritative_bytes_total": bytes_total,
        "op_kind_formula_used": "sparse_gather_sdp_hybrid",
        "sparse_gather_sdp": {
            "tokens_selected_per_query": T,
            "is_causal": is_causal_sel,
            "causal_visible_frac": vis_frac,
            "selected_kv_gb": sel_kv_bytes / 1e9,
            "m_eff_gate": m_eff,
            "on_xmx": on_xmx,
            "attn_flops": attn_flops,
        },
        "xmx_gate_m_eff": m_eff,
        "attn_on_xmx": on_xmx,
        "attn_flops": attn_flops,
        "xmx_peak_tflops_used": xmx_peak(dtype, hw) or hw["xmx_tflops"],
        "xve_macother_peak_tflops_used": mac_other_peak,
        "xve_nonlinear_peak_tflops_used": nl_peak,
    }
    return flops_total, xmx_ms, xve_ms, compute_ms, detail


_LINEAR_MIXER_RE = re.compile(r"gdn|gated[ _-]?delta|delta[ _-]?rule|linear[ _-]?attention|mamba|ssm|recurrent", re.I)
_KV_MIXER_RE = re.compile(r"kv[ _-]?cache|paged|sdpa|flash|softmax attention|attention decode|decode attention", re.I)
# Sparse attention: each decode step reads only the selected KV (top-k tokens /
# blocks) plus the indexer's keys. A stage text naming one of these while the
# layer is declared (or inferred) as dense 'attention' is a contract error.
_SPARSE_MIXER_RE = re.compile(r"sparse[ _-]?attention|top[ _-]?k[ _-]?(?:kv|token|block|select)|selected[ _-]?(?:kv|token|slot|block)|"
                              r"indexer|lightning[ _-]?index|\bdsa\b|\bnsa\b|\bqsa\b|infllm", re.I)


def _infer_mixer(contract, Hkv, D, L):
    """axes.mixer absent: a stage whose ops/name describe a recurrent mixer
    (GDN, delta rule, linear attention, SSM) and none describing KV attention
    => 'linear_attention', even when attention-style axes are filled in (a GDN
    layer has head_dim/heads, and a caller may copy context_len from the serving
    config). Otherwise 'attention' when KV axes are set."""
    text = " ".join(f"{st.get('name', '')} {st.get('ops', '')}" for st in contract["kernel"].get("stages", []))
    text += " " + str(contract["kernel"].get("name", ""))
    if _LINEAR_MIXER_RE.search(text) and not _KV_MIXER_RE.search(text):
        return "linear_attention"
    if _SPARSE_MIXER_RE.search(text) and contract["kernel"].get("axes", {}).get("tokens_selected_per_query"):
        return "sparse_attention"
    return "attention" if (Hkv and D and L) else "linear_attention"


def sparse_mixer_text(contract):
    """True when the stages / kernel name describe a sparse-attention mixer
    (top-k selected KV, an indexer, DSA / NSA / QSA / InfLLM). director_agent
    refuses such a layer declared as mixer 'attention'."""
    text = " ".join(f"{st.get('name', '')} {st.get('ops', '')}" for st in contract["kernel"].get("stages", []))
    text += " " + str(contract["kernel"].get("name", ""))
    return bool(_SPARSE_MIXER_RE.search(text))


def _recurrent_state_bytes_from_io(contract):
    """Bytes of the in-place recurrent state one rank holds: every input that an
    output declares with inplace_of (GDN conv + ssm state). Per rank, so one
    rank's shape (the shape field is the per-rank shape under rank_paths)."""
    io = contract.get("io_buffers", {})
    targets = {o.get("inplace_of") for o in io.get("output_bins", []) if o.get("inplace_of")}
    total = 0.0
    for e in io.get("input_bins", []):
        if e.get("name") in targets:
            n = 1
            for d in e["shape"]:
                n *= d
            total += n * dtype_bytes(e["dtype"])
    return total


def compute_decoder_layer_decode_flops(contract, hw):
    """op_kind 'decoder_layer_decode': one whole decoder layer at decode (e.g.
    an attention+MoE or GDN+MoE monokernel). The declared bins hold the full
    expert pool, but one call streams only the dense weights + top_k experts,
    plus the mixer's own traffic, so bytes come from kernel.axes and are
    returned as authoritative. FLOPs are priced on XVE (M=1 GEMV).

    Mixer traffic depends on kernel.axes.mixer:
      'attention' (default when n_kv_heads/head_dim/context_len are given):
          KV-cache read, batch * context_len * n_kv_heads * head_dim * 2 * width.
      'linear_attention' (GDN / gated delta net / any fixed-size recurrent
          state): the state is read once and written once per call, a size
          that does NOT grow with context: 2 * batch * recurrent_state_bytes
          (axes.recurrent_state_bytes per sequence, else the in-place inputs of
          io_buffers). context_len is ignored for this mixer.
      'sparse_attention' (top-k selected KV + an indexer: DSA / NSA / QSA /
          InfLLMv2): each step reads only the selected KV, S = min(context_len,
          tokens_selected_per_query) positions x kv_bytes_per_pos (default
          n_kv_heads * head_dim * 2 * width, at least one 64 B cache line per
          position), plus, once context_len > tokens_selected_per_query, the
          indexer keys of EVERY context position (context_len x
          indexer_bytes_per_pos, compressed keys amortized per position) and
          the int32 index of the selection. The indexer term is the part that
          grows with context. context_len <= tokens_selected_per_query is the
          dense attention read, byte-equal with mixer 'attention'.
    axes.mixer_bytes (any mixer): the caller's own per-call mixer byte count
    (computed from the model) replaces the formula; recorded with
    mixer_bytes_source 'caller'."""
    axes = contract["kernel"]["axes"]
    B = axes["batch"]
    Sq = axes.get("seq_q", 1)
    Hq, Hkv, D, L = (axes.get(k, 0) for k in ("n_q_heads", "n_kv_heads", "head_dim", "context_len"))
    mixer = axes.get("mixer") or _infer_mixer(contract, Hkv, D, L)
    dtype = contract["precision"]["dtype"]
    kv_bytes = state_bytes = indexer_bytes = index_bytes = 0.0
    attn_flops = indexer_flops = 0.0
    S = None
    notes = []
    if mixer not in ("attention", "linear_attention", "sparse_attention"):
        raise ValueError(f"unknown kernel.axes.mixer {mixer!r}")
    if mixer == "linear_attention":
        per_seq = axes.get("recurrent_state_bytes")
        if per_seq is None:
            io_state = _recurrent_state_bytes_from_io(contract)
            # the io bins hold the state of the batch's sequences already
            per_seq = io_state / max(B, 1)
            notes.append("recurrent_state_bytes from the in-place io_buffers inputs")
        state_bytes = 2.0 * B * float(per_seq)   # read + write back
        if L:
            notes.append("context_len ignored: a linear-attention state does not grow with context")
        # recurrent step ~ 4 MACs per state element (decay, k^T S, rank-1 update, S q)
        attn_flops = 8.0 * B * Sq * float(per_seq) / 4.0 if per_seq else 0.0
    elif mixer == "sparse_attention":
        T = axes.get("tokens_selected_per_query")
        if not T:
            raise ValueError("mixer 'sparse_attention' needs kernel.axes.tokens_selected_per_query "
                             "(the KV positions one decode step reads: selected tokens / blocks + window + sinks)")
        S = min(L, int(T)) if L else int(T)
        per_pos = float(axes.get("kv_bytes_per_pos") or Hkv * D * 2.0 * dtype_bytes(dtype))
        if per_pos <= 0:
            raise ValueError("mixer 'sparse_attention' needs kv_bytes_per_pos or n_kv_heads/head_dim")
        sparse_active = bool(L) and L > S
        if sparse_active:
            per_pos = max(per_pos, 64.0)  # a gathered position costs at least one cache line
        kv_bytes = B * S * per_pos
        ix_per_pos = float(axes.get("indexer_bytes_per_pos") or 0.0)
        if sparse_active:
            indexer_bytes = B * L * ix_per_pos
            index_bytes = B * S * 4.0
            if not ix_per_pos:
                notes.append("indexer_bytes_per_pos absent: the indexer key read (grows with context_len) "
                             "is not priced, the floor is optimistic")
        else:
            notes.append("context_len <= tokens_selected_per_query: dense read, no indexer")
        attn_flops = 4.0 * B * Sq * Hq * D * S
        if sparse_active:
            indexer_flops = 2.0 * B * Sq * float(axes.get("indexer_heads", 0)) * float(axes.get("indexer_head_dim", 0)) * L
            attn_flops += indexer_flops
    else:
        kv_bytes = B * L * Hkv * D * 2.0 * dtype_bytes(dtype)
        attn_flops = 4.0 * B * Sq * Hq * D * L
    mixer_formula_bytes = kv_bytes + state_bytes + indexer_bytes + index_bytes
    mixer_bytes = mixer_formula_bytes
    mixer_source = "formula"
    if axes.get("mixer_bytes") is not None:
        mixer_bytes = float(axes["mixer_bytes"])
        mixer_source = "caller"
        notes.append(f"mixer_bytes from the caller ({mixer_bytes:.0f}) replaces the {mixer} formula "
                     f"({mixer_formula_bytes:.0f})")
    bytes_total = float(axes["streamed_weight_bytes"]) + mixer_bytes
    # active_weight_params absent: estimate 1 param per streamed byte (fp8
    # weights); FLOPs only feed the compute term of a memory-bound layer.
    active_params = axes.get("active_weight_params", axes["streamed_weight_bytes"])
    gemv_flops = 2.0 * active_params * B * Sq
    flops_total = gemv_flops + attn_flops
    xve_peak = hw["xve_tflops"] * precision_scale(dtype, hw.get("precision_scale", {}))
    xve_ms = flops_total / (xve_peak * 1e12) * 1000.0
    detail = {
        "decoder_layer_model": {"attention": "streamed_weight_bytes + kv_read",
                                "linear_attention": "streamed_weight_bytes + 2 x recurrent_state (read + write)",
                                "sparse_attention": "streamed_weight_bytes + selected_kv + indexer_keys + index",
                                }[mixer] + (" (mixer bytes: caller override)" if mixer_source == "caller" else ""),
        "mixer": mixer,
        "roofline_basis": ("caller_override" if mixer_source == "caller"
                           else {"attention": "dense", "linear_attention": "recurrent_state",
                                 "sparse_attention": "sparse"}[mixer]),
        "streamed_weight_bytes": float(axes["streamed_weight_bytes"]),
        "kv_read_bytes": kv_bytes,
        "recurrent_state_rw_bytes": state_bytes,
        **({"selected_positions": S, "indexer_key_bytes": indexer_bytes, "index_bytes": index_bytes,
            "indexer_flops": indexer_flops} if mixer == "sparse_attention" else {}),
        "mixer_bytes": mixer_bytes,
        "mixer_bytes_source": mixer_source,
        "gemv_flops": gemv_flops,
        "mixer_flops": attn_flops,
        "xve_macother_peak_tflops_used": xve_peak,
        "notes": notes,
        "_authoritative_bytes_total": bytes_total,
    }
    return flops_total, 0.0, xve_ms, xve_ms, detail


def _can_use_dpas(dtype):
    return primary_dtype(dtype) in ("fp16", "float16", "half", "bf16", "bfloat16")


def compute_flops_and_bound_path(contract, hw):
    op_kind = (contract["kernel"].get("op_kind") or "").lower()
    if op_kind in ATTENTION_DECODE_OP_KINDS:
        return compute_attention_decode_hybrid_flops(contract, hw)
    if op_kind == "decoder_layer_decode":
        return compute_decoder_layer_decode_flops(contract, hw)
    if op_kind == "sdp" and (contract["kernel"].get("axes") or {}).get("tokens_selected_per_query"):
        return compute_sparse_gather_sdp_flops(contract, hw)

    names = list(contract["kernel"].get("combination", [])) + [contract["kernel"].get("op_kind", "")]
    joined = " ".join(n.lower() for n in names if n)
    if op_kind == "gemv" or "gemv" in joined:
        gemv_result = compute_gemv_flops(contract, hw)
        if gemv_result is not None:
            return gemv_result
        # shapes unknowable -> fall through to the generic model below
    is_matmul_like = any(k in joined for k in MATMUL_KEYWORDS)

    dtype = contract["precision"]["dtype"]
    scales = hw.get("precision_scale", {})
    io_buffers = contract["io_buffers"]

    xmx_ms = 0.0
    xve_ms = 0.0
    flops_total = 0.0
    detail = {}

    m, n, k = (None, None, None)
    if is_matmul_like:
        m, n, k = infer_mnk(io_buffers)

    # XMX gate: only take the DPAS path for matmul-shaped kernels with M>=4 --
    # DPAS is inefficient below that (see dpas-operand-patterns). A matmul shape
    # with M<4 still costs 2*M*N*K FLOPs (that MAC work doesn't disappear),
    # it's just priced against the plain XVE ALU peak instead of XMX; it does
    # NOT fall through to the elementwise op-counting model below (that model
    # is for non-matmul-shaped kernels only).
    detail["xmx_gate_m"] = m
    if is_matmul_like and m is not None:
        matmul_flops = 2.0 * m * n * k
        flops_total += matmul_flops
        detail["matmul_mnk"] = {"m": m, "n": n, "k": k}
        detail["matmul_flops"] = matmul_flops
        if m >= 4:
            # Non-fp16 types use hw["xmx_scale"] when the platform gives one;
            # otherwise fall back to the XVE-side scaled peak (v1 gap).
            peak = xmx_peak(dtype, hw) or hw["xve_tflops"] * precision_scale(dtype, scales)
            xmx_ms = matmul_flops / (peak * 1e12) * 1000.0
            detail["xmx_peak_tflops_used"] = peak
        else:
            xve_peak = hw["xve_tflops"] * precision_scale(dtype, scales)
            xve_ms = matmul_flops / (xve_peak * 1e12) * 1000.0
            detail["xve_macother_peak_tflops_used"] = xve_peak
    else:
        elems = total_output_elements(io_buffers)
        mac_per_elem, nl_per_elem, other_per_elem = 0, 0, 0
        formula_name = None
        mac_per_elem, nl_per_elem, other_per_elem, formula_name = resolve_op_formula(contract)

        mac_flops = elems * mac_per_elem * 1.0     # mac = 1 op/elem
        nl_flops = elems * nl_per_elem * 10.0      # nonlinear = 10 ops/elem
        other_flops = elems * other_per_elem * 2.0  # other = 2 ops/elem
        flops_total += mac_flops + nl_flops + other_flops

        # Precision calibration: nonlinear transcendental units commonly
        # compute in float internally regardless of the kernel's declared
        # dtype -- price that portion against the fp32-scaled XVE peak.
        # mac/other portions are priced against the declared dtype's scale.
        macother_peak = hw["xve_tflops"] * precision_scale(dtype, scales)
        nl_peak = hw["xve_tflops"] * precision_scale("fp32", scales)
        macother_ms = (mac_flops + other_flops) / (macother_peak * 1e12) * 1000.0
        nl_ms = nl_flops / (nl_peak * 1e12) * 1000.0
        xve_ms = macother_ms + nl_ms  # same ALU path -- these do NOT overlap

        detail["op_kind_formula_used"] = formula_name
        detail["mac_ops_per_elem"] = mac_per_elem
        detail["nonlinear_ops_per_elem"] = nl_per_elem
        detail["other_ops_per_elem"] = other_per_elem
        detail["mac_flops"] = mac_flops
        detail["nonlinear_flops"] = nl_flops
        detail["other_flops"] = other_flops
        detail["xve_macother_peak_tflops_used"] = macother_peak
        detail["xve_nonlinear_peak_tflops_used"] = nl_peak

    # XMX and XVE phases are assumed to overlap within one kernel -- total
    # compute time is the max of the two, not their sum.
    compute_ms = max(xmx_ms, xve_ms)

    return flops_total, xmx_ms, xve_ms, compute_ms, detail


# ROI classification table (user-specified, full table). Each entry maps a
# ratio bucket to (category, low_min_pct, mid_min_pct): a node whose
# roofline_pct >= low_min_pct is "low ROI" (near the ceiling already, hard to
# meaningfully improve further); >= mid_min_pct but < low_min_pct is "mid";
# below mid_min_pct is "high" ROI (lots of realistic headroom).
#
# r0 = compute_ms / memory_ms   (<= 1 when memory-bound, mem bucket)
# r1 = compute_ms / memory_ms   (> 1 when compute-bound, compute bucket)
# r2 = max(xmx_ms, xve_ms) / min(xmx_ms, xve_ms)  (XMX:XVE imbalance, >= 1)
#
# NOTE: "hard" in the category names below means HARD-TO-OPTIMIZE
# (difficult), not "strongly bound" -- hard_mem_bound / hard_compute_bound_*
# / extreme_hard_compute_bound are the near-balanced shapes with no dominant
# bottleneck, where every single-sided lever is small.
#
# ┌─────┬──────────────────────────┬──────────────────┬─────────────────────┬────────────────────────────┬────────────────┬────────────────────────────────────────────────┐
# │  #  │         profile          │ compute:mem (r1) │ XMX:XVE imbalance (r2)│         category          │ low / mid pct │                    meaning                     │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 1   │ extreme bandwidth-bound  │ ≤ 1/1000         │ —                   │ extreme_mem_bound_1000x    │ 95 / 90        │ tiny compute share, pure BW problem; needs 95% │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 2   │ very strong BW-bound     │ ≤ 1/100          │ —                   │ extreme_mem_bound_100x     │ 90 / 80        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 3   │ bandwidth-bound          │ ≤ 1/10           │ —                   │ mem_bound                  │ 80 / 65        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 4   │ hard BW (near balance)   │ ≤ 1/5            │ —                   │ hard_mem_bound             │ 60 / 40        │ both legs matter now                           │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 5   │ perfect balance (hardest)│ ≤ 1.5            │ ≤ 1.5               │ extreme_hard_compute_bound │ 30 / 20        │ all 1:1:1, every lever small -> lowest threshold│
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 6   │ near balance             │ ≤ 2              │ ≤ 2                 │ ultra_hard_compute_bound   │ 35 / 25        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 7   │ close to balance         │ ≤ 3              │ ≤ 3                 │ super_hard_compute_bound   │ 40 / 30        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 8   │ hard compute, balanced   │ ≤ 5              │ ≤ 5                 │ hard_compute_bound_b       │ 45 / 35        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 9   │ hard compute, imbalanced │ ≤ 5              │ > 5                 │ hard_compute_bound_a       │ 50 / 40        │ XMX:XVE imbalance -> clear lever (shift work)   │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 10  │ mid compute, imbalanced  │ (5, 100]         │ ≥ 10                │ compute_bound_a            │ 65 / 50        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 11  │ mid compute, balanced    │ (5, 100]         │ < 10                │ compute_bound_b            │ 60 / 45        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 12  │ extreme compute, dual    │ > 100            │ ≥ 100               │ extreme_compute_bound_100x │ 80 / 70        │ compute-dominated AND one path 100x the other   │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 13  │ extreme compute, strong  │ > 100            │ [10, 100)           │ extreme_compute_bound_a    │ 70 / 55        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 14  │ extreme compute, mid     │ > 100            │ [5, 10)             │ extreme_compute_bound_b    │ 70 / 55        │                                                │
# ├─────┼──────────────────────────┼──────────────────┼─────────────────────┼────────────────────────────┼────────────────┼────────────────────────────────────────────────┤
# │ 15  │ extreme compute, balanced│ > 100            │ < 5                 │ compute_bound_a (neighbor) │ 75 / 60        │                                                │
# └─────┴──────────────────────────┴──────────────────┴─────────────────────┴────────────────────────────┴────────────────┴────────────────────────────────────────────────┘
#
# For BOTH ratios, larger = further from a 1:1:1 balance = easier to find a
# lever to pull (higher low_min_pct -- more of the range still counts as
# worthwhile). Smaller (closer to 1) = harder (lower low_min_pct). The two
# axes don't combine via a simple min/max -- the table is hand-coded exactly,
# tightest-balanced tiers first, with the combinations the table didn't
# explicitly cover mapped to the nearest documented neighbor (noted inline):
# mem rows fall through to _MEM_BOUND_FALLBACK (hard_mem_bound) for r0 in
# (1/5, 1]; compute rows 10/11 split at r2 >= 10 -> a, else -> b (r2 in
# [5, 10) included in b); row 12 is checked FIRST (r1 >= 100 AND r2 >= 100,
# its r1 threshold is >= not strictly >), then rows 13-15 partition the
# remaining r1 > 100 region at r2 >= 10 / >= 5 / < 5.
_MEM_BOUND_BUCKETS = [
    # (max compute:mem ratio i.e. compute_ms/memory_ms <=, category, low, mid_low)
    (1.0 / 1000.0, "extreme_mem_bound_1000x", 95, 90),
    (1.0 / 100.0, "extreme_mem_bound_100x", 90, 80),
    (1.0 / 10.0, "mem_bound", 80, 65),
    (1.0 / 5.0, "hard_mem_bound", 60, 40),
]
_MEM_BOUND_FALLBACK = ("hard_mem_bound", 60, 40)


def _classify_compute_bound(r1, r2):
    """r1 = compute_ms/memory_ms (>1, how compute-bound), r2 =
    max(xmx_ms,xve_ms)/min(...) (>=1, how imbalanced the two compute paths
    are). Implements the user-specified table above verbatim (rows 5-15),
    tightest-balanced tiers first; unlisted ratio combinations map to the
    nearest documented neighbor as noted in the table comment."""
    if r1 <= 1.5 and r2 <= 1.5:
        return "extreme_hard_compute_bound", 30, 20
    if r1 <= 2 and r2 <= 2:
        return "ultra_hard_compute_bound", 35, 25
    if r1 <= 3 and r2 <= 3:
        return "super_hard_compute_bound", 40, 30
    if r1 <= 5 and r2 <= 5:
        return "hard_compute_bound_b", 45, 35
    if r1 <= 5:  # r2 > 5 -- same r1 band as hard_compute_bound_b, imbalanced path
        return "hard_compute_bound_a", 50, 40
    # Row 12 (dual-extreme) checked FIRST: r1 >= 100 AND r2 >= 100 -- the
    # only extreme-band row whose r1 threshold is >= (not strictly >), per
    # the user-specified table.
    if r1 >= 100 and r2 >= 100:
        return "extreme_compute_bound_100x", 80, 70
    if r1 <= 100:  # r1 in (5, 100] -- compute_bound band
        if r2 >= 10:
            return "compute_bound_a", 65, 50
        return "compute_bound_b", 60, 45  # r2 < 10 (incl. the [5, 10) band) -> nearest neighbor (b)
    # r1 > 100 -- extreme band, checked in order so the bands partition r2
    # (r2 < 100 is guaranteed here by the row-12 check above):
    if r2 >= 10:
        return "extreme_compute_bound_a", 70, 55  # strong imbalance: r2 in [10, 100)
    if r2 >= 5:
        return "extreme_compute_bound_b", 70, 55  # mid imbalance: r2 in [5, 10)
    return "compute_bound_a", 75, 60  # balanced path: r2 < 5


# Lite-mode "simple kernel" rule (workflow/user_discipline.md Rule 11): a kernel
# is simple when ONE side of the roofline dominates the other by >= 100x --
# exactly the two outermost bands of the ROI table above: mem rows 1-2
# (compute:mem <= 1/100, extreme_mem_bound_100x/_1000x) and compute rows 12-15
# (compute:mem >= 100, extreme_compute_bound_*). Computed from the ratio, not
# the category name, because category "compute_bound_a" is shared by row 10
# (r1 in (5, 100]) and row 15 (r1 > 100). Advisory only: director_agent
# surfaces it as a warning when lite mode is requested, never as a refusal.
LITE_SIMPLE_DOMINANCE = 100.0


def classify_lite_fit(compute_ms, memory_ms):
    if memory_ms >= compute_ms:
        bound = "memory"
        dominance = (memory_ms / compute_ms) if compute_ms > 0 else float("inf")
    else:
        bound = "compute"
        dominance = (compute_ms / memory_ms) if memory_ms > 0 else float("inf")
    return {
        "simple": dominance >= LITE_SIMPLE_DOMINANCE,
        "dominance_ratio": dominance,
        "bound": bound,
        "rule": "simple iff max(compute_ms, memory_ms) / min(compute_ms, memory_ms) >= 100 "
                "(ROI table rows 1-2 or 12-15)",
    }


def classify_roi(compute_ms, memory_ms, xmx_ms, xve_ms):
    if memory_ms >= compute_ms:
        ratio = (compute_ms / memory_ms) if memory_ms > 0 else 0.0
        for max_ratio, category, low, mid_low in _MEM_BOUND_BUCKETS:
            if ratio <= max_ratio:
                return {"category": category, "low_min_pct": low, "mid_min_pct": mid_low}
        category, low, mid_low = _MEM_BOUND_FALLBACK
        return {"category": category, "low_min_pct": low, "mid_min_pct": mid_low}

    r1 = compute_ms / memory_ms if memory_ms > 0 else float("inf")
    hi = max(xmx_ms, xve_ms)
    lo = min(xmx_ms, xve_ms)
    r2 = (hi / lo) if lo > 0 else float("inf")
    category, low, mid_low = _classify_compute_bound(r1, r2)
    return {"category": category, "low_min_pct": low, "mid_min_pct": mid_low}


# Latency floor (skills/roofline/SKILL.md "Latency floor"). Below a few
# microseconds a kernel is pure latency: launch, first-wave ramp, the final
# write-back and the grid-wide drain dominate, and roofline_pct stops meaning
# anything. Every serialized grid-wide synchronization (a kernel launch on the
# critical path, or an in-kernel barrier across all work-groups) costs about
# this much on every platform measured so far.
LATENCY_FLOOR_US_PER_SYNC = 5.0


def default_sync_stages(contract):
    """Upper-bound estimate of serialized grid-wide syncs per call when
    director_agent passes no --sync-stages: one per declared stage of a module
    (kernel.stages), otherwise one (a single op = one launch)."""
    stages = (contract.get("kernel") or {}).get("stages") or []
    return max(1, len(stages))


def apply_latency_floor(roi, roofline_ms, sync_stages, source="default"):
    """Lower the ROI thresholds so that a node at or under the latency floor
    (LATENCY_FLOOR_US_PER_SYNC x serialized syncs) is "low" ROI whatever its
    roofline_pct. Equivalent rule: low iff optimized_ms <= max(roofline_ms /
    table_low, floor_ms). Kernels whose whole roofline sits under the floor
    get the category "latency_floor". Never raises a threshold."""
    n = max(1, int(sync_stages))
    floor_ms = LATENCY_FLOOR_US_PER_SYNC * n / 1000.0
    out = dict(roi)
    table_low, table_mid = roi["low_min_pct"], roi["mid_min_pct"]
    out["table_category"] = roi["category"]
    out["table_low_min_pct"] = table_low
    out["table_mid_min_pct"] = table_mid
    floor_pct = 100.0 * roofline_ms / floor_ms if floor_ms > 0 else 100.0
    applied = floor_pct < table_low
    if applied:
        out["low_min_pct"] = floor_pct
        out["mid_min_pct"] = floor_pct * table_mid / table_low
    if roofline_ms < floor_ms:
        out["category"] = "latency_floor"
    out["latency_floor"] = {
        "us_per_sync": LATENCY_FLOOR_US_PER_SYNC,
        "sync_stages": n,
        "sync_stages_source": source,
        "floor_ms": floor_ms,
        "applied": applied,
        "rule": "low ROI iff optimized_ms <= max(roofline_ms * 100 / table_low_min_pct, floor_ms); "
                "floor_ms = 5 us x serialized grid-wide syncs (launches on the critical path + in-kernel all-WG barriers)",
    }
    return out


def tier_main(argv):
    """--tier <roofline.json> <optimized_ms> [--sync-count N] [--roofline-ms X]:
    verify_agent's per-node ROI tier. The node's floor uses min(director's
    sync_stages, the node's own measured sync count): a design that removes
    syncs (math-equivalent restructuring) lowers its own floor, one that adds
    syncs never earns an easier target."""
    import argparse
    ap = argparse.ArgumentParser(prog="roofline_calc.py --tier")
    ap.add_argument("roofline_json")
    ap.add_argument("optimized_ms", type=float)
    ap.add_argument("--sync-count", type=int, default=None)
    ap.add_argument("--roofline-ms", type=float, default=None,
                    help="roofline_ms used for roofline_pct (default: roofline.json roofline_ms)")
    a = ap.parse_args(argv)
    with open(a.roofline_json) as f:
        r = json.load(f)
    roi = r["kernel_roofline_roi"]
    base = {k: roi[k] for k in ("category", "low_min_pct", "mid_min_pct")}
    if "table_category" in roi:
        base = {"category": roi["table_category"], "low_min_pct": roi["table_low_min_pct"], "mid_min_pct": roi["table_mid_min_pct"]}
    est = (roi.get("latency_floor") or {}).get("sync_stages", 1)
    n = min(est, a.sync_count) if a.sync_count else est
    roofline_ms = a.roofline_ms if a.roofline_ms else r["roofline_ms"]
    node_roi = apply_latency_floor(base, roofline_ms, n,
                                   "node_measured" if a.sync_count and a.sync_count < est else "director_estimate")
    pct = 100.0 * roofline_ms / a.optimized_ms
    tier = "low" if pct >= node_roi["low_min_pct"] else ("mid" if pct >= node_roi["mid_min_pct"] else "high")
    node_roi["tier"] = tier
    node_roi["latency_floor"]["node_sync_count"] = a.sync_count
    print(json.dumps({"roofline_pct": pct, "kernel_roofline_roi": node_roi}, indent=2))


def measured_view(compute_ms, memory_ms, nominal_mhz, measured_mhz, source="hw_numbers", comm_ms=0.0):
    """Roofline at the clock actually seen: compute scales with 1/clock, memory and the TP comm term do not."""
    c = compute_ms * float(nominal_mhz) / float(measured_mhz)
    return {
        "clock_mhz": measured_mhz,
        "nominal_clock_mhz": nominal_mhz,
        "clock_source": source,
        "compute_ms": c,
        "memory_ms": memory_ms,
        "roofline_ms": max(c, memory_ms) + comm_ms,
        **({"comm_ms": comm_ms} if comm_ms else {}),
        "bound": "compute" if c >= memory_ms else "memory",
    }


def rescale_main(path, measured_mhz):
    with open(path) as f:
        r = json.load(f)
    nom = r.get("roofline_nominal", {}).get("clock_mhz") or r.get("inputs_used", {}).get("nominal_clock_mhz")
    if not nom:
        print("roofline_calc: --rescale needs a roofline.json computed with nominal_clock_mhz", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(measured_view(r["compute_ms"], r["memory_ms"], nom, float(measured_mhz), "rescale", r.get("comm_ms", 0.0)), indent=2))


def tp_comm_term(contract):
    """platform.tp: the comm term added to the per-rank roofline.

    Under TP every declared io_buffers shape is PER RANK (a sharded weight is
    its shard), and every rank streams from its own DRAM, so the memory and
    compute floors above are already per rank. The all-reduces are serial
    with the layer's dataflow in the baseline, so the floor adds them:
        comm_ms = n_allreduce * (alpha + bytes / bw)
    n_allreduce = platform.tp.allreduces_per_call, else the number of
    kernel.stages with allreduce_after=true. Defaults alpha 7 us, 21 GB/s:
    model A2 of in-kernel-p2p-allreduce/references/comm-cost-model.md
    (measured on 2x B70, 4 KB messages). The PCIe floor (2 x one-way write
    latency) is lower; pass comm_alpha_us to price an in-kernel target
    against it. Returns (comm_ms, detail) or (0.0, None) without tp."""
    tp = (contract.get("platform") or {}).get("tp")
    if not tp:
        return 0.0, None
    n = tp.get("allreduces_per_call")
    source = "platform.tp.allreduces_per_call"
    if n is None:
        stages = (contract.get("kernel") or {}).get("stages") or []
        n = sum(1 for st in stages if st.get("allreduce_after"))
        source = "kernel.stages[].allreduce_after"
    alpha_us = float(tp.get("comm_alpha_us", 7.0))
    bw = float(tp.get("comm_bw_gbps", 21.0))
    nbytes = float(tp.get("allreduce_bytes", 0))
    comm_ms = n * (alpha_us / 1000.0 + nbytes / (bw * 1e9) * 1000.0)
    return comm_ms, {
        "tp_size": tp.get("size"),
        "allreduces_per_call": n,
        "allreduces_source": source,
        "allreduce_bytes": nbytes,
        "comm_alpha_us": alpha_us,
        "comm_bw_gbps": bw,
        "comm_ms": comm_ms,
        "comm_model": "n * (alpha + bytes/bw), serial with the per-rank roofline",
    }


def _self_test_decoder_layer_mixers():
    """--self-test: the sparse_attention mixer against the dense one and hand counts."""
    hw = {"xve_tflops": 12.0}
    base_axes = {"batch": 1, "seq_q": 1, "n_q_heads": 8, "n_kv_heads": 2, "head_dim": 128,
                 "context_len": 33280, "streamed_weight_bytes": 34054282}

    def run(axes, name="layer", stages=()):
        c = {"kernel": {"name": name, "op_kind": "decoder_layer_decode", "axes": axes, "stages": list(stages)},
             "precision": {"dtype": "bf16"}, "io_buffers": {}}
        return compute_decoder_layer_decode_flops(c, hw)

    ok = True
    dense = run(dict(base_axes, mixer="attention"))
    # 1. selection covering the whole context == the dense read, bytes and FLOPs
    full = run(dict(base_axes, mixer="sparse_attention", tokens_selected_per_query=40000, indexer_bytes_per_pos=64))
    ok &= full[4]["_authoritative_bytes_total"] == dense[4]["_authoritative_bytes_total"]
    ok &= full[0] == dense[0]
    # 2. top-2048 of 33280 + 64 B indexer keys per position: hand count
    sp = run(dict(base_axes, mixer="sparse_attention", tokens_selected_per_query=2048, indexer_bytes_per_pos=64,
                  indexer_heads=16, indexer_head_dim=64))
    d = sp[4]
    ok &= d["kv_read_bytes"] == 2048 * 1024 and d["indexer_key_bytes"] == 33280 * 64 and d["index_bytes"] == 2048 * 4
    ok &= d["_authoritative_bytes_total"] == 34054282 + 2048 * 1024 + 33280 * 64 + 2048 * 4
    ok &= d["roofline_basis"] == "sparse" and d["selected_positions"] == 2048
    ok &= d["indexer_flops"] == 2.0 * 16 * 64 * 33280
    # 3. the indexer term grows with context, the selected KV does not
    sp2 = run(dict(base_axes, context_len=2 * 33280, mixer="sparse_attention", tokens_selected_per_query=2048,
                   indexer_bytes_per_pos=64))[4]
    ok &= sp2["kv_read_bytes"] == d["kv_read_bytes"] and sp2["indexer_key_bytes"] == 2 * d["indexer_key_bytes"]
    # 4. caller override
    ov = run(dict(base_axes, mixer="attention", mixer_bytes=4227072))[4]
    ok &= ov["_authoritative_bytes_total"] == 34054282 + 4227072 and ov["roofline_basis"] == "caller_override"
    # 5. missing selection budget is an error; stage text detection and inference
    try:
        run(dict(base_axes, mixer="sparse_attention"))
        ok = False
    except ValueError:
        pass
    st = [{"name": "indexer", "ops": "lightning indexer + top-k token select"}, {"name": "attn", "ops": "sparse attention"}]
    ok &= sparse_mixer_text({"kernel": {"name": "layer", "stages": st}})
    ok &= not sparse_mixer_text({"kernel": {"name": "layer", "stages": [{"name": "attn", "ops": "paged attention decode"}]}})
    inf = run(dict(base_axes, tokens_selected_per_query=2048), stages=st)[4]
    ok &= inf["mixer"] == "sparse_attention"
    print("SELF_TEST", "OK" if ok else "FAIL")
    return 0 if ok else 1


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        sys.exit(_self_test_decoder_layer_mixers())
    if len(sys.argv) >= 2 and sys.argv[1] == "--tier":
        tier_main(sys.argv[2:])
        return
    sync_stages, sync_source = None, "default"
    if "--sync-stages" in sys.argv:
        i = sys.argv.index("--sync-stages")
        sync_stages, sync_source = int(sys.argv[i + 1]), "director_estimate"
        del sys.argv[i:i + 2]
    if len(sys.argv) == 4 and sys.argv[1] == "--rescale":
        rescale_main(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) != 3:
        print("Usage: roofline_calc.py <input_contract.json> <hw_numbers.json> [--sync-stages N]\n"
              "       roofline_calc.py --rescale <roofline.json> <measured_clock_mhz>\n"
              "       roofline_calc.py --tier <roofline.json> <optimized_ms> [--sync-count N] [--roofline-ms X]", file=sys.stderr)
        sys.exit(2)

    with open(sys.argv[1]) as f:
        contract = json.load(f)
    with open(sys.argv[2]) as f:
        hw = json.load(f)

    io_buffers = contract["io_buffers"]
    bw_gbps = hw["bw_gbps"]

    flops_total, xmx_ms, xve_ms, compute_ms, detail = compute_flops_and_bound_path(contract, hw)
    # Hybrid models may carry the REAL streamed-bytes figure (e.g. sparse
    # gather SDP's selected-KV traffic differs from the dense-declared bins);
    # declared-bin bytes remain the default for every plain model.
    auth_bytes = detail.pop("_authoritative_bytes_total", None)
    bytes_total = auth_bytes if auth_bytes else total_bytes(io_buffers)

    memory_ms = bytes_total / (bw_gbps * 1e9) * 1000.0
    comm_ms, comm_detail = tp_comm_term(contract)
    roofline_ms = max(compute_ms, memory_ms) + comm_ms
    bound = "compute" if compute_ms >= memory_ms else "memory"
    if comm_detail:
        detail["tp_comm"] = comm_detail

    dominant_peak_tflops = detail.get("xmx_peak_tflops_used") if xmx_ms >= xve_ms else detail.get("xve_macother_peak_tflops_used")
    ai = flops_total / bytes_total if bytes_total > 0 else float("inf")
    ridge_point = (dominant_peak_tflops * 1e12) / (bw_gbps * 1e9) if dominant_peak_tflops else None

    roi = classify_roi(compute_ms, memory_ms, xmx_ms, xve_ms)
    roi = apply_latency_floor(roi, roofline_ms,
                              sync_stages if sync_stages is not None else default_sync_stages(contract),
                              sync_source)

    result = {
        "ai": ai,
        "ridge_point": ridge_point,
        "roofline_ms": roofline_ms,
        "compute_ms": compute_ms,
        "compute_ms_xmx": xmx_ms,
        "compute_ms_xve": xve_ms,
        "memory_ms": memory_ms,
        **({"comm_ms": comm_ms} if comm_detail else {}),
        "bound": bound,
        "kernel_roofline_roi": roi,
        "lite_mode_fit": classify_lite_fit(compute_ms, memory_ms),
        "roofline_nominal": {
            "clock_mhz": hw.get("nominal_clock_mhz"),
            "compute_ms": compute_ms,
            "memory_ms": memory_ms,
            "roofline_ms": roofline_ms,
            "bound": bound,
        },
        **({"roofline_measured": measured_view(compute_ms, memory_ms, hw["nominal_clock_mhz"], hw["measured_clock_mhz"], comm_ms=comm_ms)}
           if hw.get("nominal_clock_mhz") and hw.get("measured_clock_mhz") else {}),
        "inputs_used": {
            "flops_total": flops_total,
            "bytes_total": bytes_total,
            "bw_gbps": bw_gbps,
            **({"nominal_clock_mhz": hw["nominal_clock_mhz"]} if hw.get("nominal_clock_mhz") else {}),
            **detail,
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
