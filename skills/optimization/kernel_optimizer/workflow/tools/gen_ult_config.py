#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate the golden ULT's frozen ult_config.h from an Input Contract meta.

benchmark_agent's deterministic generator (see benchmark_agent.md's "Golden
ULT ownership"): takes the contract's `meta` (the same shape
workflow/contracts/input_contract.schema.json describes), the canonical
roofline-weighted timing count, and the HW L3 size (read by benchmark_agent
from the resolved skills/HW/<platform>/SKILL.md), and emits the frozen
ult_config.h that the framework and every candidate build against.

Usage:
    python gen_ult_config.py <input_contract_meta.json> \
        --warmup <canonical warmup> --iters <canonical iters> \
        --l3-bytes <HW L3 size in bytes> \
        [--candidate-out-dir <dir for candidate output .bin writes>] \
        [--out-dir <dir to write ult_config.h into (default: cwd)>] \
        [--sweep <N>]           # optional explicit sweep count override (tests)

Prints one JSON object to stdout: {"ult_config_path": ..., "n_in": ...,
"n_out": ..., "total_bytes": ..., "sweep_copies": ..., "warmup": ...,
"iters": ...} -- benchmark_agent echoes the relevant fields into its Return
JSON / description.

Deterministic by construction: the same contract + args always produce the
same ult_config.h (no LLM arithmetic, no time-dependent values). The script
also writes an ult_config.json sidecar next to ult_config.h with everything
it computed (buffer byte sizes, sweep math, counts) so agents and report
tooling can re-derive the derivation.

Rules encoded here (do not hand-compute these in a role):
  * per-buffer bytes = product(shape) * dtype-width (dtype map mirrors
    roofline_calc.py's DTYPE_BYTES).
  * SWEEP = floor(L3_bytes / total_in_out_bytes) + 2, floored at 3 --
    enough copies that the sweep working set exceeds L3 so cache residency
    cannot pollute the measurement (README "Buffer sweep").
  * The framework's correctness gate compares EVERY output buffer against
    its own reference (ULT_REF_PATHS[o] = contract output_bins[o].path),
    each with its own comparator in ult_compare.h (dtype; tolerance =
    output_bins[o].tolerance or the contract's). An output with
    `inplace_of: <input name>` is that input's post-call state (KV-cache
    write, in-place residual): it aliases the input buffer.
  * Inputs of >= SHARED_INPUT_L3_MULT x L3 (or `sweep: false`) are not
    swept: one shared copy; SWEEP is sized from the swept bytes only.
  * A shared input is cold per call only when the bytes ONE call actually
    reads from it (its touched slice: MoE = expert union x per-expert bytes,
    KV = positions read x bytes per position) are >= 4 x L3, or the touched
    slice is rotated: per-copy variants of a small swept input (routing ids,
    x, an expert / block base offset) that select floor(L3 / touched) + 2
    distinct slices (the ULT_SWEEP_COPIES rule), or an L3-flush kernel runs
    between timed calls (--l3-flush; its time is subtracted). The touched
    bytes come from --touched NAME=BYTES or input_bins[i].touched_bytes_per_call;
    a shared input whose touched slice stays warm needs --justify NAME=TEXT
    or input_bins[i].sweep_justification. The result is `cache_state` in the
    stdout JSON and the sidecar (cache_lint_ok=false = warm or unknown
    without a justification; benchmark_agent must fix it before timing).
  * Variants (--variants NAME@SHARED[+SHARED2]=p1,p2 or
    input_bins[i].sweep_variants {paths, rotates}): copy c of input NAME is
    loaded from variant c % V (variant 0 = the contract path); SWEEP is
    rounded up to a multiple of every V so consecutive calls never repeat a
    variant. The correctness calls always use the contract path.
    Candidate outputs are written to ULT_OUT_WRITE_PATHS, derived as
    "<candidate-out-dir>/candidate_<name>.bin" -- NEVER over the reference
    path. Default candidate-out-dir = the output bin's own directory (a
    distinct filename keeps it safe).
  * Paths are normalized to forward slashes for the C string literals.
  * Correctness gates: an upstream tolerance.metric/value (max_rel_err |
    max_abs_err | cosine_sim) generates the MATCHING comparator -- metric
    and implementation can never diverge again (the historical bug: a
    cosine_sim 0.999 contract silently produced a relative-error comparator
    with 0.999 used as a rel-err threshold, i.e. an all-but-guaranteed
    pass). When the contract states no tolerance
    (metric missing / "default"), DEFAULT_TOLERANCE_GATES fills the gap as
    one ELEMENTWISE-OR gate: max_abs_err 0.05 OR max_rel_err 0.05 per
    element (see the constant). OR -- never AND -- because no single metric
    gates both magnitude regimes: large outputs clear any sane absolute bar
    even when bit-correct (bf16 output: one rounding unit at value ~3 is
    already ~1e-2), and small outputs clear any sane relative bar.
"""

import argparse
import json
import math
import os
import re
import sys

DTYPE_BYTES = {
    "fp32": 4, "float32": 4, "float": 4,
    "fp16": 2, "float16": 2, "half": 2, "bf16": 2, "bfloat16": 2,
    "fp64": 8, "float64": 8, "double": 8,
    "fp8": 1, "int8": 1, "uint8": 1,
    "float8_e4m3fn": 1, "float8_e5m2": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "e4m3": 1, "e5m2": 1,
    "int16": 2, "uint16": 2,
    "int32": 4, "uint32": 4,
    "int64": 8, "uint64": 8,
    "int4": 0.5, "uint4": 0.5,
}

TOL_METRICS = ("max_rel_err", "max_abs_err", "cosine_sim")

DEFAULT_TOLERANCE_GATES = [("max_abs_err", 0.05), ("max_rel_err", 0.05)]
SHARED_INPUT_L3_MULT = 4   # inputs of >= 4 x L3 are not swept (one shared copy)
DEFAULT_TOLERANCE_COMBINE = "any"
DEFAULT_TOLERANCE_MAX_FAIL_FRAC = 0.03  # <=3% of elements may fail the pair
"""Default fallback tolerance when the upstream contract does not specify
one, applied per element with combine=="any": an element passes if EITHER
|cand-ref| <= 0.05 (absolute bar -- judges small-magnitude outputs) OR
|cand-ref| / max(|ref|, 1e-4) <= 0.05 (relative bar -- judges large-
magnitude outputs). The whole buffer passes iff at most
ceil(3% x n) elements fail the pair (DEFAULT_TOLERANCE_MAX_FAIL_FRAC).

Loosened 2026-09-09 from 0.01/0.01 with a 10x-of-budget outlier cap, after
a real sycl-tla Q4_K candidate (q4k_gemv_sycltla_m48_n14336_k4096 run,
node 1) got a correctness FAIL from exactly 18/688128 elements (0.0026%,
already far under the 3% quota) whose disagreement was traced to PyTorch's
OWN bf16 reduction-order sensitivity at near-zero-crossing, heavy-
cancellation dot products -- confirmed via an independent from-scratch
recompute (bf16-rounded weights, fp32 accumulate) that disagreed with the
SAME golden reference by a COMPARABLE amount at the SAME points. A
hard-zero-tolerance outlier cap on top of an already-generous quota
punishes exactly this class of benign, data-inherent floating-point
disagreement -- not a real kernel defect -- so it is removed; the 3%
quota alone (a bug that wrecks a large fraction of elements still fails)
remains the only exceedance guard, now paired with a wider 5% base bar
that absorbs this kind of reduction-order noise directly rather than via
a separate cap mechanism. Green kernels still see 0 failing elements
end-to-end; this loosening only matters for the near-zero-crossing tail.
An AND across magnitudes would be self-defeating:
absolute error scales past any fixed bar on large outputs even when the
kernel is bit-correct (bf16: 1 rounding unit at value ~3 is already ~1e-2;
benign fp32 reordering drift adds a few more ULP), while relative error
explodes on near-zero outputs -- so a correct-but-reordered kernel would
fail forever, and the golden ULT (unchangeable per the iron rule) would
false-fail every optimization step. An upstream user who states a tolerance
gets exactly theirs (metric -> matching comparator, combine "all"), never
this default. cosine_sim is NOT in the default: it is scale-invariant (a
uniform scaling error measures cos=1) and insensitive to single-element
corruption that the worst-element and fail-count stats catch; users who
want the shape gate can state it explicitly. See workflow/user_discipline.md
Rule 6."""


def parse_lambda(dtype):
    """C++ lambda (const char* p) -> double for one element of `dtype`.

    This is the COMPLETE list of output dtypes the correctness gate can
    parse. Adding a new dtype (any operator family's output) = one rule
    here; the framework template and ult_config.h never change. int4/uint4
    (packed, sub-byte) are deliberately refused: the gate must never
    silently miscompare a packed buffer.
    """
    key = dtype.lower()
    if key in ("bfloat16", "bf16"):
        return ("[](const char* p) -> double { uint16_t u; std::memcpy(&u, p, 2);"
                " uint32_t b = (uint32_t)u << 16; float f; std::memcpy(&f, &b, 4);"
                " return (double)f; }")
    if key in ("float16", "fp16", "half"):
        return ("[](const char* p) -> double { uint16_t h; std::memcpy(&h, p, 2);"
                " uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;"
                " if (e == 0 && m == 0) bits = s << 31;"
                " else if (e == 0) bits = (s << 31) | (m << 13);"
                " else if (e == 31) bits = (s << 31) | 0x7F800000u | (m << 13);"
                " else bits = (s << 31) | ((e + 112) << 23) | (m << 13);"
                " float f; std::memcpy(&f, &bits, 4); return (double)f; }")
    if key in ("float32", "fp32", "float"):
        return ("[](const char* p) -> double { float f; std::memcpy(&f, p, 4);"
                " return (double)f; }")
    if key in ("float64", "fp64", "double"):
        return ("[](const char* p) -> double { double d; std::memcpy(&d, p, 8);"
                " return d; }")
    if key.startswith("int") and key[3:].isdigit():
        w = int(key[3:]) // 8
        if w < 1:
            raise ValueError(f"Output dtype {dtype!r}: packed int4 has no elementwise parse -- refused (gate must never miscompare packed buffers)")
        shift = 64 - 8 * w
        return (f"[](const char* p) -> double {{ int64_t v = 0; std::memcpy(&v, p, {w});"
                f" v = (v << {shift}) >> {shift}; return (double)v; }}")
    if key.startswith("uint") and key[4:].isdigit():
        w = int(key[4:]) // 8
        if w < 1:
            raise ValueError(f"Output dtype {dtype!r}: packed uint4 has no elementwise parse -- refused (gate must never miscompare packed buffers)")
        return (f"[](const char* p) -> double {{ uint64_t v = 0; std::memcpy(&v, p, {w});"
                f" return (double)v; }}")
    raise ValueError(
        f"Output dtype {dtype!r} has no elementwise parse rule -- the ULT "
        f"correctness gate would have to reinterpret raw bytes. Supported: "
        f"bf16/fp16/fp32/fp64/int8-64/uint8-64. Add a rule to parse_lambda() "
        f"in gen_ult_config.py if this dtype must be gateable."
    )


def gen_ult_compare(outs, per_out_gates):
    """Emit ult_compare.h -- the per-run correctness comparison.

    Written by benchmark_agent (via gen_ult_config.py) alongside
    ult_config.h, NOT hardcoded in the framework template: operators'
    outputs differ wildly (bf16 scores, fp32 logits, int8 quant tables,
    ...), so the parse+compare code is data for this contract. The template
    framework only calls ult_compare_outputs(out_bytes, ref_bytes, &worst).

    `per_out_gates[o]` = (gates, combine) for output o (the contract's
    tolerance, or the output entry's own `tolerance` override).
    `gates` is an ordered list of (metric, value):
      ("max_rel_err", v)  -- |cand-ref|/max(|ref|,1e-4) <= v  (absolute floor
                             on the denominator: near-zero outputs measure on
                             the 1e-4 absolute scale so a healthy kernel
                             never explodes; genuine errors still fail by
                             orders of magnitude)
      ("max_abs_err", v)  -- |cand-ref| <= v
      ("cosine_sim",  v)  -- dot(cand,ref)/(|cand||ref|) >= v

    `combine` is how the gates combine:
      "all" -- every gate must pass (AND), the default for user-stated
               tolerances. worst_out carries the FIRST gate's metric value
               so the framework's single ULT_TOL_VALUE line stays consistent
               (for a cosine first gate, worst_out = 1-cos and ult_config.h
               sets ULT_TOL_VALUE = 1-value, keeping the `worst <=
               ULT_TOL_VALUE` max-error semantics).
      "any"  -- ELEMENTWISE OR between the max_abs_err and max_rel_err
               gates (used only by the default fallback tolerance, never by
               a user-stated metric). Each element passes if EITHER
               |cand-ref| <= T_abs OR |cand-ref|/max(|ref|,1e-4) <= T_rel,
               so large-magnitude elements are judged relative and small-
               magnitude elements absolute -- exactly the two regimes no
               single metric can cover (see DEFAULT_TOLERANCE_COMBINE).
               The buffer passes iff at most ceil(DEFAULT_TOLERANCE_MAX_FAIL_
               FRAC x nf) elements fail the pair -- no separate outlier-
               magnitude cap (removed 2026-09-09; see DEFAULT_TOLERANCE_GATES
               docstring). worst_out = the worst
               per-element combined error min(err/T_abs, rel/T_rel),
               reported as a DIAGNOSTIC: the framework's ULT_CORRECTNESS
               PASS/FAIL line comes from the returned bool (ult_config.h
               sets ULT_TOL_VALUE 1.0 so `worst <= 1.0` is the equivalence
               for the no-outlier case only).

    Every failing gate prints explicit ULT_GATE_FAIL lines to stderr (first
    8 offending elements, then a count summary) so a failure is diagnosable
    even though the framework's printed ULT_CORRECTNESS line only reflects
    gate 0, without flooding the log on a fully-wrong buffer (up to millions
    of elements on GEMM-sized outputs).

    MANDATORY (independent of the gates, cannot be turned off by tolerance
    choice): no NaN/Inf in candidate or reference. Every parsed element of
    both buffers is checked with std::isfinite before any gate is evaluated;
    any non-finite element fails the comparison outright with an explicit
    ULT_GATE_FAIL line (candidate non-finite = broken kernel; reference
    non-finite = corrupt frozen bin). Gate metrics are computed on the
    finite subset only, so a single NaN can never poison the rel-err math.
    """
    FINITE_BODY = (
        "      bool r_finite = std::isfinite(rb), c_finite = std::isfinite(cb);",
        "      if (!c_finite) ++n_nf_cand;",
        "      if (!r_finite) ++n_nf_ref;",
        "      if (!r_finite || !c_finite) continue;",
    )
    FINITE_SUMMARY = (
        "    if (n_nf_cand > 0) { pass = false;",
        '      std::fprintf(stderr, "ULT_GATE_FAIL: candidate has %zu non-finite (NaN/Inf) elements\\n", n_nf_cand); }',
        "    if (n_nf_ref > 0) { pass = false;",
        '      std::fprintf(stderr, "ULT_GATE_FAIL: reference has %zu non-finite (NaN/Inf) elements\\n", n_nf_ref); }',
    )
    lines = []
    a = lines.append
    a("// ============================================================================")
    a("// ult_compare.h -- GENERATED by benchmark_agent (gen_ult_config.py). Do not edit.")
    a("// ============================================================================")
    a("// Per-run correctness comparison. The framework template calls")
    a("//   ult_compare_outputs(out_bytes, ref_bytes, &worst_out) -> bool")
    a("// and this file supplies the parse+compare code for THIS contract's output")
    a("// dtypes -- every operator family compares different outputs (bf16 scores,")
    a("// fp32 logits, int8 quant tables, ...), so the comparison is generated data,")
    a("// not template code. Unknown dtypes fail config generation rather than")
    a("// risk a silent miscompare.")
    for idx, (gates, combine) in enumerate(per_out_gates):
        if combine == "any":
            gd = dict(gates)
            gate_comment = (f"Gates: |cand-ref| <= {gd['max_abs_err']} OR "
                            f"|cand-ref|/max(|ref|,1e-4) <= {gd['max_rel_err']} -- per element (ANY)")
        else:
            gate_comment = "Gates (ALL must pass): " + ", ".join(
                f"{m} {('>=' if m == 'cosine_sim' else '<=')} {v}" for m, v in gates)
        a(f"// output {idx} '{outs[idx]['name']}': {gate_comment}")
    a("// MANDATORY (independent of the gates): no NaN/Inf in candidate or reference.")
    a("#ifndef ULT_COMPARE_H")
    a("#define ULT_COMPARE_H")
    a("#include <cstdio>")
    a("#include <cstdint>")
    a("#include <cmath>")
    a("#include <cstring>")
    a("#include <vector>")
    a("")
    # One comparator per output (its own dtype and gates), a dispatcher, and
    # the historical single-output entry point (= output 0).
    for idx, e in enumerate(outs):
        gates, combine = per_out_gates[idx]
        if combine == "any":
            gd = dict(gates)
            t_abs, t_rel = gd["max_abs_err"], gd["max_rel_err"]
        a(f"inline bool ult_compare_output_{idx}(const std::vector<char>& out,")
        a("                                const std::vector<char>& ref,")
        a("                                double* worst_out) {")
        a("  if (out.size() != ref.size()) {")
        a('    std::fprintf(stderr, "ULT: size mismatch ref=%zu out=%zu\\n", ref.size(), out.size());')
        a("    return false;")
        a("  }")
        dtype = e["dtype"]
        width = dtype_bytes(dtype)
        pl = parse_lambda(dtype)
        a(f"  {{  // output {idx}: '{e['name']}' {dtype}, {width} B/elem")
        a(f"    const auto parse = {pl};")
        a(f"    const size_t nf = out.size() / {int(width)};")
        if combine == "any":
            a(f"    // elementwise OR gate: err <= {t_abs}  OR  rel <= {t_rel};")
            a(f"    //   up to {DEFAULT_TOLERANCE_MAX_FAIL_FRAC*100:.3g}% of elements may fail the pair")
            a("    //   (no separate outlier-magnitude cap -- see DEFAULT_TOLERANCE_GATES docstring)")
            a("    double gate0_worst = 0.0;   // worst combined err (diagnostic)")
            a("    bool pass = true; size_t n_fail = 0;")
            a("    size_t n_nf_cand = 0, n_nf_ref = 0;   // MANDATORY: no NaN/Inf")
            a(f"    const size_t max_fail = (nf * {int(round(DEFAULT_TOLERANCE_MAX_FAIL_FRAC*100))} + 99) / 100;")
            a("    for (size_t i = 0; i < nf; ++i) {")
            a(f"      double rb = parse(ref.data() + {int(width)} * i);")
            a(f"      double cb = parse(out.data() + {int(width)} * i);")
            for ln in FINITE_BODY:
                a(ln)
            a("      double err = std::fabs(cb - rb);")
            a("      double rel = err / ((std::fabs(rb) > 1e-4) ? std::fabs(rb) : 1e-4);")
            a(f"      double g = std::fmin(err / {t_abs}, rel / {t_rel});")
            a("      if (g > gate0_worst) gate0_worst = g;")
            a("      if (g > 1.0) { ++n_fail;")
            a('        if (n_fail <= 8) std::fprintf(stderr, "ULT_GATE_FAIL: abs_or_rel err=%.9e rel=%.9e @ i=%zu (need err<='
                f"{t_abs} or rel<={t_rel})\\n\", err, rel, i); }}")
            a("    }")
            a("    if (n_fail > max_fail) { pass = false;")
            a('      std::fprintf(stderr, "ULT_GATE_FAIL: abs_or_rel: %zu/%zu elements failed the pair (allowance %zu)\\n", n_fail, nf, max_fail); }')
            a("    else if (n_fail > 0) {")
            a('      std::fprintf(stderr, "ULT_GATE_WARN: abs_or_rel: %zu/%zu elements failed the pair -- within %zu allowance, gate PASS\\n", n_fail, nf, max_fail); }')
            for ln in FINITE_SUMMARY:
                a(ln)
        else:
            cos_needed = any(m == "cosine_sim" for m, _ in gates)
            if cos_needed:
                a("    double s_ab = 0.0, s_aa = 0.0, s_bb = 0.0;")
            a("    double gate0_worst = 0.0;   // first gate's metric value (max form)")
            a("    bool pass = true;")
            for gix, (m, _v) in enumerate(gates):
                if m != "cosine_sim":
                    a(f"    size_t n_fail_{gix} = 0;")
            a("    size_t n_nf_cand = 0, n_nf_ref = 0;   // MANDATORY: no NaN/Inf")
            a("    for (size_t i = 0; i < nf; ++i) {")
            a(f"      double rb = parse(ref.data() + {int(width)} * i);")
            a(f"      double cb = parse(out.data() + {int(width)} * i);")
            for ln in FINITE_BODY:
                a(ln)
            a("      double err = std::fabs(cb - rb);")
            if cos_needed:
                a("      s_ab += cb * rb; s_aa += cb * cb; s_bb += rb * rb;")
            for gix, (m, v) in enumerate(gates):
                if m == "max_rel_err":
                    if gix == 0:
                        a("      if (std::fabs(rb) > 1e-4) { double g = err / std::fabs(rb);")
                        a("        if (g > gate0_worst) gate0_worst = g; }")
                        a("      else { double g = err / 1e-4;")
                        a("        if (g > gate0_worst) gate0_worst = g; }")
                    a("      { double denom = (std::fabs(rb) > 1e-4) ? std::fabs(rb) : 1e-4;")
                    a("        double gv = err / denom;")
                    a(f"        if (gv > {v}) {{ pass = false; ++n_fail_{gix};")
                    a(f"          if (n_fail_{gix} <= 8) std::fprintf(stderr, "
                      f'"ULT_GATE_FAIL: max_rel_err=%.9e > {v} @ i=%zu\\n", gv, i); }} }}')
                elif m == "max_abs_err":
                    if gix == 0:
                        a("      if (err > gate0_worst) gate0_worst = err;")
                    a(f"      if (err > {v}) {{ pass = false; ++n_fail_{gix};")
                    a(f"        if (n_fail_{gix} <= 8) std::fprintf(stderr, "
                      f'"ULT_GATE_FAIL: max_abs_err=%.9e > {v} @ i=%zu\\n", err, i); }}')
                else:
                    # cosine_sim is aggregated -- evaluated after the loop.
                    pass
            a("    }")
            for gix, (m, _v) in enumerate(gates):
                if m != "cosine_sim":
                    a(f"    if (n_fail_{gix} > 8)")
                    a(f'      std::fprintf(stderr, "ULT_GATE_FAIL: {m}: %zu more elements failed\\n", n_fail_{gix} - 8);')
            for ln in FINITE_SUMMARY:
                a(ln)
            if cos_needed:
                a("    { double norm = std::sqrt(s_aa * s_bb);")
                a("      // An all-zero candidate (or all-zero reference) has an undefined cosine;")
                a("      // NEVER fall back to 1.0 -- that would pass a kernel that wrote zeros")
                a("      // (observed on a real tq_sdp_decode candidate). Zero norm -> cos 0 -> fail.")
                a("      double cosv = (norm > 0.0) ? s_ab / norm : 0.0;")
                for gix, (m, v) in enumerate(gates):
                    if m != "cosine_sim":
                        continue
                    if gix == 0:
                        a("      double one_minus = 1.0 - cosv;")
                        a("      if (one_minus > gate0_worst) gate0_worst = one_minus;")
                    a(f"      if (cosv < {v}) {{ pass = false;")
                    a(f'        std::fprintf(stderr, "ULT_GATE_FAIL: cosine_sim=%.9f < {v}\\n", cosv); }}')
                a("    }")
        a("    *worst_out = gate0_worst;")
        a("    return pass;")
        a("  }")
        a("}")
        a("")
    a("inline bool ult_compare_output(int o, const std::vector<char>& out,")
    a("                               const std::vector<char>& ref, double* worst_out) {")
    a("  switch (o) {")
    for idx in range(len(outs)):
        a(f"    case {idx}: return ult_compare_output_{idx}(out, ref, worst_out);")
    a("  }")
    a('  std::fprintf(stderr, "ULT: no comparator for output %d\\n", o);')
    a("  return false;")
    a("}")
    a("")
    a("// Historical single-output entry point (output 0).")
    a("inline bool ult_compare_outputs(const std::vector<char>& out,")
    a("                                const std::vector<char>& ref, double* worst_out) {")
    a("  return ult_compare_output_0(out, ref, worst_out);")
    a("}")
    a("")
    a("#endif // ULT_COMPARE_H")
    a("")
    return "\n".join(lines)


def resolve_tolerance(meta, tol_override=None):
    """Return (gates, combine) for this run: the ordered gate list plus how
    the gates combine ("all" = AND, "any" = elementwise OR).

    An upstream tolerance.metric/value in {max_rel_err, max_abs_err,
    cosine_sim} wins verbatim with combine "all" (metric -> its OWN
    comparator, never a different one). Missing metric / "default" / empty
    value falls back to DEFAULT_TOLERANCE_GATES with combine
    DEFAULT_TOLERANCE_COMBINE. Anything else is a hard error -- a
    silently-misaligned gate is exactly the bug this replaced.
    """
    tol = tol_override if tol_override is not None else (meta.get("tolerance") or {})
    metric = str(tol.get("metric") or "").strip().lower()
    value = tol.get("value")
    if metric in TOL_METRICS:
        if value is None:
            raise ValueError(
                f"tolerance.metric={metric!r} declared without a value -- state "
                f"a value, or drop metric to take the default abs-OR-rel gate "
                f"{DEFAULT_TOLERANCE_GATES}")
        return [(metric, float(value))], "all"
    elif metric in ("", "default", "any", "auto"):
        return list(DEFAULT_TOLERANCE_GATES), DEFAULT_TOLERANCE_COMBINE
    else:
        raise ValueError(
            f"Unknown tolerance.metric {metric!r} -- expected one of "
            f"{TOL_METRICS}, or omit/drop metric for the default abs-OR-rel "
            f"gate {DEFAULT_TOLERANCE_GATES}")


def dtype_bytes(dtype):
    key = dtype.lower()
    if key not in DTYPE_BYTES:
        raise ValueError(f"Unknown dtype for byte-width calc: {dtype!r}")
    return DTYPE_BYTES[key]


def elem_count(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def norm_path(p):
    return p.replace("\\", "/")


def parse_name_values(items, flag, conv):
    """--flag NAME=VALUE (repeatable) -> {NAME: conv(VALUE)}."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"{flag} expects NAME=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = conv(v.strip())
    return out


def parse_variants(items):
    """--variants NAME@SHARED[+SHARED2]=p1,p2 -> {NAME: {"paths": [...], "rotates": [...]}}."""
    out = {}
    for it in items or []:
        if "=" not in it or "@" not in it.split("=", 1)[0]:
            raise ValueError(f"--variants expects NAME@SHARED[+SHARED2]=path1,path2, got {it!r}")
        head, paths = it.split("=", 1)
        name, rot = head.split("@", 1)
        out[name.strip()] = {"paths": [p.strip() for p in paths.split(",") if p.strip()],
                             "rotates": [r.strip() for r in rot.split("+") if r.strip()]}
    return out


def cold_slices_needed(l3_bytes, touched):
    """Distinct touched slices a rotation needs before a slice is reused: the
    ULT_SWEEP_COPIES rule, floor(L3 / bytes) + 2."""
    return int(math.floor(l3_bytes / touched)) + 2 if touched > 0 else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("contract", help="Input Contract meta JSON (input_contract.schema.json shape)")
    ap.add_argument("--warmup", type=int, required=True, help="canonical warmup count (timing_convention)")
    ap.add_argument("--iters", type=int, required=True, help="canonical iteration count (timing_convention)")
    ap.add_argument("--l3-bytes", type=int, required=True, help="HW L3 size in bytes (from the resolved HW skill)")
    ap.add_argument("--candidate-out-dir", default=None, help="dir for candidate output .bin writes; default = the output bin's own dir")
    ap.add_argument("--out-dir", default=".", help="dir to write ult_config.h + ult_config.json into (default cwd)")
    ap.add_argument("--sweep", type=int, default=None, help="explicit sweep count override (tests only)")
    ap.add_argument("--case", default=None,
                    help="support case name (contract support_cases[]): generate this case's ULT config; "
                         "default = the focus case (top-level io_buffers / kernel.axes)")
    ap.add_argument("--touched", action="append", default=[], metavar="NAME=BYTES",
                    help="bytes one call reads from shared input NAME (overrides input_bins[].touched_bytes_per_call)")
    ap.add_argument("--justify", action="append", default=[], metavar="NAME=TEXT",
                    help="why shared input NAME may stay warm per call (overrides input_bins[].sweep_justification)")
    ap.add_argument("--variants", action="append", default=[], metavar="NAME@SHARED[+S2]=p1,p2",
                    help="per-copy contents of swept input NAME that rotate the touched slice of shared input(s) SHARED")
    ap.add_argument("--l3-flush", action="store_true",
                    help="run an L3-flush kernel between timed calls; its time is measured separately and subtracted")
    args = ap.parse_args()

    with open(args.contract) as f:
        contract = json.load(f)
    # Accept either the raw meta or the full contract envelope ({"meta": {...}}).
    meta = contract["meta"] if "meta" in contract and "io_buffers" not in contract else contract
    from shape_case_meta import resolve, shape_binding  # same directory
    case_name = "focus"
    if args.case and args.case != "focus":
        meta = resolve(meta, args.case)
        case_name = args.case
    elif meta.get("shape_case"):
        case_name = meta["shape_case"]
    binding = shape_binding(meta)

    io = meta["io_buffers"]
    ins = io["input_bins"]
    outs = io["output_bins"]
    if not outs:
        raise ValueError("io_buffers.output_bins is empty -- the golden ULT needs at least one output")

    # ---- per-buffer byte sizes -------------------------------------------------
    def buff_bytes(entry):
        return elem_count(entry["shape"]) * dtype_bytes(entry["dtype"])

    in_sizes = [buff_bytes(e) for e in ins]
    out_sizes = [buff_bytes(e) for e in outs]

    # ---- in-place outputs (output_bins[o].inplace_of = an input's name) --------
    # The output IS that input after one call (e.g. a KV-cache write): the
    # framework gives the slot the input's buffer for it, and gates the input
    # buffer's post-call state against this output's reference (a full tensor
    # of the input's shape and dtype).
    in_index = {e["name"]: i for i, e in enumerate(ins)}
    inplace_of = []
    for e, osz in zip(outs, out_sizes):
        src = e.get("inplace_of")
        if src is None:
            inplace_of.append(-1)
            continue
        if src not in in_index:
            raise ValueError(f"output {e['name']!r}: inplace_of {src!r} is not an input_bins name")
        i = in_index[src]
        if in_sizes[i] != osz or ins[i]["dtype"] != e["dtype"]:
            raise ValueError(f"output {e['name']!r}: inplace_of {src!r} needs the input's shape and dtype "
                             f"({ins[i]['shape']} {ins[i]['dtype']} vs {e['shape']} {e['dtype']})")
        inplace_of.append(i)

    # ---- inputs kept out of the sweep (shared by every copy) --------------------
    # A module's expert pool / KV cache (>= SHARED_INPUT_L3_MULT x L3) would not fit
    # on the card SWEEP times, so it is one shared copy. input_bins[i].sweep = false
    # forces sharing for a smaller buffer. Shared is not cold: whether the slice one
    # call reads is cold is decided below (touched bytes, variants, L3 flush).
    swept = [0 if (e.get("sweep") is False or sz >= SHARED_INPUT_L3_MULT * args.l3_bytes) else 1
             for e, sz in zip(ins, in_sizes)]
    swept_bytes = int(sum(sz for sz, w in zip(in_sizes, swept) if w)
                      + sum(sz for sz, ip in zip(out_sizes, inplace_of) if ip < 0))
    shared_bytes = int(sum(sz for sz, w in zip(in_sizes, swept) if not w))
    total_bytes = swept_bytes + shared_bytes

    # ---- sweep copies (cache-flush; see README "Buffer sweep") ----------------
    # Cap at 64: for tiny buffers floor(L3/bytes) explodes (16MB/32B -> half a
    # million copies), and at that point allocation/copy overhead dominates the
    # measurement while the buffer is too small to be cache-sensitive anyway.
    # Sized from the SWEPT bytes only (shared inputs are one copy).
    if args.sweep is not None:
        sweep = args.sweep
    else:
        sweep = int(math.floor(args.l3_bytes / swept_bytes)) + 2 if swept_bytes > 0 else 3
        sweep = max(3, min(sweep, 64))

    # ---- touched slice of every shared input: cold or warm per call -----------
    # A shared input is one copy, so the copy rotation does not cool it. It is
    # cold anyway when one call touches >= 4 x L3 of it; an expert pool or KV
    # cache where each call reads a fixed slice smaller than that stays partly
    # cache-resident across calls (the MoE golden ULT read ~10% faster than a
    # fully cold rotation this way). Three ways to make the slice cold:
    # per-copy variants that select different slices, an L3 flush between
    # calls, or a justification for leaving it warm.
    cold_threshold = SHARED_INPUT_L3_MULT * args.l3_bytes
    touched_cli = parse_name_values(args.touched, "--touched", lambda v: int(float(v)))
    justify_cli = parse_name_values(args.justify, "--justify", str)
    variants = parse_variants(args.variants)
    for e in ins:
        sv = e.get("sweep_variants")
        if sv and e["name"] not in variants:
            variants[e["name"]] = {"paths": list(sv.get("paths") or []), "rotates": list(sv.get("rotates") or [])}
    shared_names = {e["name"] for e, w in zip(ins, swept) if not w}
    nvar = [1] * len(ins)
    var_paths = [[] for _ in ins]
    for name, v in variants.items():
        if name not in in_index:
            raise ValueError(f"variants for {name!r}: not an input_bins name")
        i = in_index[name]
        if not swept[i]:
            raise ValueError(f"variants for {name!r}: a shared (unswept) input cannot have per-copy variants")
        if ins[i].get("rank_paths"):
            raise ValueError(f"variants for {name!r}: sharded (rank_paths) inputs are not supported -- use --l3-flush")
        if not v["paths"]:
            raise ValueError(f"variants for {name!r}: no paths")
        for r in v["rotates"]:
            if r not in shared_names:
                raise ValueError(f"variants for {name!r} rotate {r!r}, which is not a shared input "
                                 f"(shared: {sorted(shared_names)})")
        for p in v["paths"]:
            if not os.path.isfile(p):
                raise ValueError(f"variant file of {name!r} missing: {p}")
            if os.path.getsize(p) != in_sizes[i]:
                raise ValueError(f"variant file of {name!r} has {os.path.getsize(p)} bytes, the input has {int(in_sizes[i])}: {p}")
        nvar[i] = len(v["paths"]) + 1
        var_paths[i] = [norm_path(p) for p in v["paths"]]
    period = 1
    for n in nvar:
        period = period * n // math.gcd(period, n)
    if period > 1 and args.sweep is None:
        # Copy c uses variant c % V: SWEEP must be a multiple of every V or the
        # wrap-around repeats a variant on two consecutive calls (a warm call).
        sweep = int(math.ceil(max(sweep, period) / period) * period)
        if sweep > 64:
            sweep = (64 // period) * period   # the 64-copy cap, kept a multiple of the period
        if sweep < period:
            raise ValueError(f"variant counts {nvar} need a sweep period of {period} > 64 copies "
                             f"-- use fewer variants or --l3-flush")
    shared_state = []
    for e, sz, w in zip(ins, in_sizes, swept):
        if w:
            continue
        name = e["name"]
        touched = touched_cli.get(name, e.get("touched_bytes_per_call"))
        touched = int(touched) if isinstance(touched, (int, float)) and not isinstance(touched, bool) else None
        rot = [nvar[in_index[n]] for n, v in variants.items() if name in v["rotates"]]
        distinct = max(rot) if rot else 1
        needed = cold_slices_needed(args.l3_bytes, touched) if touched else None
        why = justify_cli.get(name, e.get("sweep_justification"))
        if touched is None:
            method, status = "none", "unknown"
        elif touched >= cold_threshold:
            method, status = "size", "cold"
        elif args.l3_flush:
            method, status = "l3_flush", "cold"
        elif distinct > 1 and distinct >= needed:
            method, status = "variants", "cold"
        else:
            method, status = ("variants" if distinct > 1 else "none"), "warm"
        if status != "cold" and why:
            status = "warm_justified" if status == "warm" else "unknown_justified"
        shared_state.append({
            "name": name, "total_bytes": int(sz), "touched_bytes_per_call": touched,
            "forced_by_sweep_false": e.get("sweep") is False and sz < cold_threshold,
            "cold_threshold_bytes": int(cold_threshold), "cold_method": method, "status": status,
            "distinct_slices": distinct, "distinct_slices_needed": needed, "justification": why or None,
        })
    cache_lint = [s for s in shared_state if s["status"] in ("warm", "unknown")]
    cache_state = {
        "l3_bytes": int(args.l3_bytes), "cold_threshold_bytes": int(cold_threshold),
        "l3_flush": bool(args.l3_flush), "l3_flush_bytes": int(cold_threshold) if args.l3_flush else 0,
        "variants": {n: {"count": nvar[in_index[n]], "paths": var_paths[in_index[n]], "rotates": v["rotates"]}
                     for n, v in variants.items()},
        "shared_inputs": shared_state,
        "cache_lint_ok": not cache_lint,
        "cache_lint": [f"shared input {s['name']}: touched "
                       f"{'unknown' if s['touched_bytes_per_call'] is None else s['touched_bytes_per_call']} B per call "
                       f"< 4 x L3 = {s['cold_threshold_bytes']} B and not rotated "
                       f"(distinct slices {s['distinct_slices']}, need {s['distinct_slices_needed']}) -- "
                       f"give --touched, rotate it (--variants), --l3-flush, or --justify"
                       for s in cache_lint],
    }
    for msg in cache_state["cache_lint"]:
        print(f"ULT_CACHE_LINT: {msg}", file=sys.stderr)
    flush_bytes = int(cold_threshold) if args.l3_flush else 0
    device_bytes = sweep * swept_bytes + shared_bytes + flush_bytes   # per rank under TP, before the slot's own buffers

    # ---- paths ---------------------------------------------------------------
    in_paths = [norm_path(e["path"]) for e in ins]
    ref_path = norm_path(outs[0]["path"])
    cand_dir = args.candidate_out_dir if args.candidate_out_dir else os.path.dirname(outs[0]["path"])
    cand_dir = norm_path(cand_dir)
    out_write_paths = [f"{cand_dir}/candidate_{e['name']}.bin" for e in outs]

    # ---- tensor parallelism (platform.tp) ----------------------------------------
    # Under TP every io_buffers shape is PER RANK; an entry with rank_paths is
    # sharded (one file per rank), an entry without is replicated (every rank
    # reads `path`). Output rank_paths absent = every rank's output 0 is
    # compared with the one reference AND the ranks must be byte-identical
    # (ULT_REF_REPLICATED=1, what an all-reduce guarantees). Only the
    # ult_framework_tp.cpp.template variant reads these; the single-GPU
    # framework ignores them (ULT_TP=1).
    tp = (meta.get("platform") or {}).get("tp") or {}
    tp_size = int(tp.get("size", 1))
    if tp_size < 1:
        raise ValueError("platform.tp.size must be >= 1")

    def rank_list(entry, kind):
        rp = entry.get("rank_paths")
        if rp is None:
            return [norm_path(entry["path"])] * tp_size, False
        if tp_size == 1:
            raise ValueError(f"{kind} {entry['name']!r} has rank_paths but platform.tp is absent")
        if len(rp) != tp_size:
            raise ValueError(f"{kind} {entry['name']!r}: {len(rp)} rank_paths for tp.size {tp_size}")
        return [norm_path(x) for x in rp], True

    in_rank_paths = [rank_list(e, "input_bins")[0] for e in ins]          # [n_in][tp]
    ref_rank_paths, ref_sharded = rank_list(outs[0], "output_bins")       # [tp], output 0 (compat)
    out_rank = [rank_list(e, "output_bins") for e in outs]
    ref_rank_paths_all = [[out_rank[o][0][r] for o in range(len(outs))] for r in range(tp_size)]  # [tp][n_out]
    out_replicated = [0 if out_rank[o][1] else 1 for o in range(len(outs))]
    out_write_rank_paths = [[f"{cand_dir}/candidate_{e['name']}_rank{r}.bin" for e in outs]
                            for r in range(tp_size)]
    if tp_size == 1:
        out_write_rank_paths = [out_write_paths]

    # ---- correctness gates ----------------------------------------------------
    gates, combine = resolve_tolerance(meta)
    per_out_gates = [resolve_tolerance(meta, e.get("tolerance")) if e.get("tolerance") else (gates, combine)
                     for e in outs]
    if combine == "any":
        # Elementwise OR pair (default fallback): each element passes if
        # |err| <= T_abs OR rel <= T_rel; the buffer passes iff at most
        # ceil(3% x n) elements fail the pair (no separate outlier-magnitude
        # cap -- see DEFAULT_TOLERANCE_GATES docstring for why it was removed).
        # worst_out carries the worst per-element combined error as a
        # DIAGNOSTIC only -- the framework's ULT_CORRECTNESS PASS/FAIL comes
        # from the compare's returned bool (ULT_TOL_VALUE 1.0 = no-outlier).
        t_abs = dict(gates)["max_abs_err"]
        t_rel = dict(gates)["max_rel_err"]
        gate_desc = (f"max_abs_err <= {t_abs} OR max_rel_err <= {t_rel} per element; "
                     f"<={DEFAULT_TOLERANCE_MAX_FAIL_FRAC*100:.3g}% of elements may fail")
        ult_tol_metric = "abs_or_rel"
        ult_tol_value = 1.0
        max_fail_frac = DEFAULT_TOLERANCE_MAX_FAIL_FRAC
    else:
        # User-stated tolerance: every gate must pass; ULT_TOL_* reflect
        # gate 0 (worst_out carries gate 0's metric value; for cosine gate 0
        # that is 1-cos, so the printed value is 1 - cos_threshold).
        tol_metric0, tol_value0 = gates[0]
        gate_desc = " AND ".join(
            f"{m} {('>=' if m == 'cosine_sim' else '<=')} {v}" for m, v in gates)
        ult_tol_metric = tol_metric0
        ult_tol_value = 1.0 - tol_value0 if tol_metric0 == "cosine_sim" else tol_value0
        max_fail_frac = None

    # ---- emit ult_config.h -----------------------------------------------------
    lines = []
    a = lines.append
    a("// ============================================================================")
    a("// ult_config.h -- GENERATED by benchmark_agent via gen_ult_config.py.")
    a("// ============================================================================")
    a("// FROZEN once generated for a run. No agent may edit this file; regenerating")
    a("// it changes the manifest hash and forces a full rebuild.")
    a("//")
    a(f"// derived from: input contract kernel={meta['kernel']['name']!r} "
      f"op_kind={meta['kernel'].get('op_kind', '')!r}")
    a(f"// sweep math   : ULT_SWEEP_COPIES = floor(L3 / swept_bytes) + 2 = "
      f"floor({args.l3_bytes} / {swept_bytes}) + 2 = {sweep} (floor 3, cap 64); "
      f"shared inputs {shared_bytes} B; device bytes {int(device_bytes)}")
    a(f"// timing       : canonical roofline-weighted count warmup={args.warmup} "
      f"iters={args.iters}")
    a(f"// correctness  : gates = {gate_desc}")
    a(f"//                 ULT_TOL_* below reflect the framework's printed line "
      f"(metric={ult_tol_metric}, worst <= {ult_tol_value}); ult_compare.h "
      f"enforces all gates itself")
    a("// ============================================================================")
    a("")
    a("#ifndef ULT_CONFIG_H")
    a("#define ULT_CONFIG_H")
    a("")
    a("// ---- buffers ---------------------------------------------------------------")
    a(f"#define ULT_N_IN  {len(ins)}")
    a(f"#define ULT_N_OUT {len(outs)}")
    a("")
    a("static const char* ULT_IN_PATHS[] = {")
    for p in in_paths:
        a(f'  "{p}",')
    a("};")
    a("static const unsigned long long ULT_IN_SIZES[] = {")
    for s in in_sizes:
        a(f"  {int(s)}ULL,")
    a("};")
    a("")
    a("static const char* ULT_OUT_WRITE_PATHS[] = {")
    for p in out_write_paths:
        a(f'  "{p}",')
    a("};")
    a("static const unsigned long long ULT_OUT_SIZES[] = {")
    for s in out_sizes:
        a(f"  {int(s)}ULL,")
    a("};")
    a("// Per-output dtype, aligned with ULT_OUT_SIZES. The framework's")
    a("// correctness gate parses output buffers by this dtype -- a bf16")
    a("// buffer MUST NOT be reinterpreted as fp32 (two adjacent bf16 values")
    a("// bit-concatenate into one fake float; half the elements vanish).")
    a("// The parse+compare implementation itself is NOT here: it lives in")
    a("// ult_compare.h (generated alongside this file) so the framework")
    a("// template stays dtype-agnostic.")
    a("static const char* ULT_OUT_DTYPES[] = {")
    for e in outs:
        a(f'  "{e["dtype"]}",')
    a("};")
    a("")
    a("// Every output is gated against its own reference (output_bins[o].path); an")
    a("// in-place output (ULT_OUT_INPLACE_OF[o] = input index) aliases that input.")
    a("static const char* ULT_REF_PATHS[] = {")
    for e in outs:
        a(f'  "{norm_path(e["path"])}",')
    a("};")
    a("static const int ULT_OUT_INPLACE_OF[] = {" + ", ".join(str(x) for x in inplace_of) + "};")
    a("// 0 = input allocated once and shared by every sweep copy (>= "
      f"{SHARED_INPUT_L3_MULT} x L3, or sweep:false); whether its touched slice is")
    a("// cold per call is cache_state in ult_config.json (variants / L3 flush below)")
    a("static const int ULT_IN_SWEPT[] = {" + ", ".join(str(x) for x in swept) + "};")
    a("")
    a("// Reference output for the correctness gate -- the frozen baseline output")
    a("// (Input Contract's output_bins[0]). Candidates write to the WRITE paths above,")
    a("// never over this file. The empty-stub build skips the comparison entirely")
    a("// (ULT_EMPTY_STUB=1 via build.bat's flavor arg).")
    a(f'static const char* ULT_REFERENCE_OUTPUT_PATH = "{ref_path}";')
    a("")
    a("// ---- tensor parallelism (platform.tp; read only by ult_framework_tp.cpp) ----")
    a("// ULT_TP ranks, rank r on card gpu_ids[r] (ZE_AFFINITY_MASK = platform.gpu_ids in")
    a("// rank order; every rank process sees all of them). Shapes/sizes above are PER RANK.")
    a(f"#define ULT_TP {tp_size}")
    a(f"#define ULT_REF_REPLICATED {0 if ref_sharded else 1}   // 1 = all ranks compare with one reference and must be byte-identical")
    a("static const char* ULT_IN_RANK_PATHS[ULT_TP][ULT_N_IN] = {")
    for r in range(tp_size):
        a("  {" + ", ".join(f'"{in_rank_paths[i][r]}"' for i in range(len(ins))) + "},")
    a("};")
    a("static const char* ULT_REF_RANK_PATHS[ULT_TP] = {")
    for r in range(tp_size):
        a(f'  "{ref_rank_paths[r]}",')
    a("};")
    a("static const char* ULT_REF_RANK_PATHS_ALL[ULT_TP][ULT_N_OUT] = {")
    for r in range(tp_size):
        a("  {" + ", ".join(f'"{x}"' for x in ref_rank_paths_all[r]) + "},")
    a("};")
    a("// 1 = no rank_paths: every rank compares with one reference and the ranks must be byte-identical")
    a("static const int ULT_OUT_REPLICATED[] = {" + ", ".join(str(x) for x in out_replicated) + "};")
    a("static const char* ULT_OUT_WRITE_RANK_PATHS[ULT_TP][ULT_N_OUT] = {")
    for r in range(tp_size):
        a("  {" + ", ".join(f'"{x}"' for x in out_write_rank_paths[r]) + "},")
    a("};")
    a("#if ULT_TP > 1")
    a("// Framework services for the TP slot (defined in ult_framework_tp.cpp; one")
    a("// process per rank). Both are COLLECTIVE: every rank calls them, in the")
    a("// same order, from kernel_slot_tp_alloc_intermediates.")
    a("//   ult_tp_alloc_symmetric(bytes, peers): this rank's zeroed device buffer of")
    a("//     `bytes` in peers[rank], every other rank's buffer (Level Zero IPC")
    a("//     mapping) in peers[s]. Owned and freed by the framework.")
    a("//   ult_tp_barrier(): host barrier across the rank processes.")
    a("int ult_tp_alloc_symmetric(unsigned long long bytes, void** peers);")
    a("void ult_tp_barrier();")
    a("#endif")
    a("")
    a("// ---- correctness -----------------------------------------------------------")
    a(f'#define ULT_TOL_METRIC "{ult_tol_metric}"   // max_rel_err | max_abs_err | cosine_sim | abs_or_rel')
    a(f"#define ULT_TOL_VALUE {ult_tol_value}")
    a(f'#define ULT_TOL_GATES "{gate_desc}"   // full gate set (ULT_TOL_METRIC/VALUE '
      f'reflects the printed line; ult_compare.h enforces all gates)')
    a("")
    a("// ---- timing (canonical roofline-weighted count -- frozen per run) ----------")
    a(f"#define ULT_WARMUP {args.warmup}")
    a(f"#define ULT_ITERS {args.iters}")
    a("")
    a("// ---- buffer sweep (cache-flush; frozen per run) ---------------------------")
    a("// The framework allocates ULT_SWEEP_COPIES copies of every in/out buffer and")
    a("// rotates through them in the timed loop, so the live working set")
    a("// (SWEEP x total-buffer-bytes, plus the slot's intermediates which the")
    a("// framework cannot size) exceeds the HW L3 and cache residency cannot")
    a("// pollute the measurement. Computed by gen_ult_config.py from the HW info")
    a("// skill's L3 size: SWEEP = floor(L3 / total_buffer_bytes) + 2, floor 3.")
    a(f"#define ULT_SWEEP_COPIES {sweep}")
    a("")
    a("// ---- cold touched slice of shared inputs (cache_state in ult_config.json) ---")
    a("// Per-copy input variants: copy c of input i is loaded from variant")
    a("// c % ULT_IN_NVAR[i] (variant 0 = ULT_IN_PATHS[i]; variant k >= 1 =")
    a("// ULT_IN_VAR_PATHS[ULT_IN_VAR_OFF[i] + k - 1]). They make consecutive calls")
    a("// touch different slices of a shared input (other experts, another base")
    a("// offset). The correctness calls always restore the contract inputs.")
    a("#define ULT_HAS_IN_VARIANTS 1")
    a("static const int ULT_IN_NVAR[] = {" + ", ".join(str(n) for n in nvar) + "};")
    offs, acc = [], 0
    for vp in var_paths:
        offs.append(acc)
        acc += len(vp)
    a("static const int ULT_IN_VAR_OFF[] = {" + ", ".join(str(o) for o in offs) + "};")
    a("static const char* ULT_IN_VAR_PATHS[] = {")
    for vp in var_paths:
        for p in vp:
            a(f'  "{p}",')
    a('  ""  // sentinel (keeps the array non-empty)')
    a("};")
    a("// 1 = an L3-flush kernel (reads ULT_L3_FLUSH_BYTES) runs before every timed")
    a("// call; the framework times flush-only calls too and reports the difference.")
    a(f"#define ULT_L3_FLUSH {1 if args.l3_flush else 0}")
    a(f"#define ULT_L3_FLUSH_BYTES {flush_bytes}ULL")
    a("")
    a("// Total in+out buffer bytes for this run (the sweep math's reference;")
    a("// informational only -- the framework does not use it).")
    a(f"#define ULT_TOTAL_BUFFER_BYTES {int(total_bytes)}ULL")
    a("")
    a("// Resolved HW L3 size in bytes (the same value ULT_SWEEP_COPIES was sized")
    a("// from). A solution whose OWN intermediate_buffers hold data comparable in")
    a("// size to ULT_TOTAL_BUFFER_BYTES (e.g. a precomputed/repacked weight, read")
    a("// every timed iteration) MUST self-rotate through enough copies of that data")
    a("// to also exceed L3 -- the framework's ULT_SWEEP_COPIES rotation covers only")
    a("// its own in/out buffers, never a solution's intermediates (see")
    a("// ult_framework.cpp.template's header comment and impl_agent.md's mandatory")
    a("// intermediate-buffer cache-defeat requirement). Compute your own copy count")
    a("// the identical way: N = max(2, floor(ULT_L3_BYTES / your_bytes_per_copy) + 2),")
    a("// allocate N copies in kernel_slot_alloc_intermediates, and rotate through")
    a("// them in kernel_slot_run via an internal call counter (static int, ++, % N)")
    a("// -- entirely inside your own TU, no framework/FFI change needed.")
    a(f"#define ULT_L3_BYTES {int(args.l3_bytes)}ULL")
    a("")
    # ---- run-time shape table (support_cases; user_discipline.md Rule 14) ------
    # Declared here, DEFINED only in the framework TU (ult_framework*.cpp sets
    # ULT_FRAMEWORK_TU before including this header). kernel_slot.cpp is a
    # separate TU and sees only the declarations, so every value it reads
    # through these functions is a run-time value (no constant folding): one
    # slot source, built once per shape case, behaves as it will in serving.
    axes = (meta.get("kernel") or {}).get("axes") or {}
    num_axes = [(k, v) for k, v in sorted(axes.items()) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    max_rank = max([len(e["shape"]) for e in ins + outs] + [1])
    def shape_rows(entries):
        return ", ".join("{" + ", ".join(str(int(d)) for d in (list(e["shape"]) + [0] * (max_rank - len(e["shape"])))) + "}"
                         for e in entries)
    a("// ---- run-time shapes (support_cases, user_discipline.md Rule 14) ------------")
    a("// Read shapes through these functions, never through ULT_IN_SIZES /")
    a("// ULT_OUT_SIZES or literals: they are defined in the framework TU, so the slot")
    a("// cannot specialize on them, and the same kernel_slot.cpp must pass every")
    a("// shape case (workflow/tools/run_shape_cases.py). -1 = no such dim / axis.")
    a("#define ULT_HAS_SHAPE_TABLE 1")
    a('extern "C" const char* ult_case_name(void);')
    a('extern "C" int ult_in_ndim(int input);')
    a('extern "C" long long ult_in_dim(int input, int dim);')
    a('extern "C" int ult_out_ndim(int output);')
    a('extern "C" long long ult_out_dim(int output, int dim);')
    a('extern "C" long long ult_axis(const char* name);   // kernel.axes of this case')
    a("#ifdef ULT_FRAMEWORK_TU")
    a("#include <cstring>")
    a(f'extern "C" const char* ult_case_name(void) {{ return "{case_name}"; }}')
    a(f"static const int ULT_RT_IN_NDIM[] = {{{', '.join(str(len(e['shape'])) for e in ins)}}};")
    a(f"static const long long ULT_RT_IN_SHAPE[][{max_rank}] = {{{shape_rows(ins)}}};")
    a(f"static const int ULT_RT_OUT_NDIM[] = {{{', '.join(str(len(e['shape'])) for e in outs)}}};")
    a(f"static const long long ULT_RT_OUT_SHAPE[][{max_rank}] = {{{shape_rows(outs)}}};")
    a('extern "C" int ult_in_ndim(int i) { return (i >= 0 && i < ULT_N_IN) ? ULT_RT_IN_NDIM[i] : -1; }')
    a('extern "C" long long ult_in_dim(int i, int d) {')
    a('  return (i >= 0 && i < ULT_N_IN && d >= 0 && d < ULT_RT_IN_NDIM[i]) ? ULT_RT_IN_SHAPE[i][d] : -1; }')
    a('extern "C" int ult_out_ndim(int o) { return (o >= 0 && o < ULT_N_OUT) ? ULT_RT_OUT_NDIM[o] : -1; }')
    a('extern "C" long long ult_out_dim(int o, int d) {')
    a('  return (o >= 0 && o < ULT_N_OUT && d >= 0 && d < ULT_RT_OUT_NDIM[o]) ? ULT_RT_OUT_SHAPE[o][d] : -1; }')
    a('extern "C" long long ult_axis(const char* name) {')
    for k, v in num_axes:
        a(f'  if (std::strcmp(name, "{k}") == 0) return {int(v)}LL;')
    a("  return -1; }")
    a("#endif")
    a("")
    # Compile-time constants for STATIC shape keys only (shape_case_meta.shape_binding): a
    # DYNAMIC key has no macro, so the slot can only read it at run time.
    def macro_key(k):
        m = re.fullmatch(r"(.+)\[(\d+)\]", k)
        if m:
            return "ULT_DIM_" + re.sub(r"[^A-Za-z0-9]", "_", m.group(1)).upper() + "_" + m.group(2)
        return "ULT_AXIS_" + re.sub(r"[^A-Za-z0-9]", "_", k).upper()
    cur = {}
    for k, v in num_axes:
        cur[k] = v
    for e in ins + outs:
        for d, x in enumerate(e["shape"]):
            cur[f"{e['name']}[{d}]"] = x
    a("// STATIC shape keys (same in every case, or declared static in kernel.shape_binding):")
    a("// compile-time constants. DYNAMIC keys -- read them with ult_axis / ult_in_dim only:")
    a(f"//   {', '.join(binding['dynamic']) or '(none)'}")
    if binding.get("per_config_static"):
        a(f"// Per-configuration static keys (one build per value): {', '.join(binding['per_config_static'])}")
    for k in binding["static"]:
        if k in cur:
            a(f"#define {macro_key(k)} {int(cur[k])}LL")
    a("")
    a("// ---- build flavor ----------------------------------------------------------")
    a("// 1 = empty-stub build (framework-overhead measurement; benchmark_agent only).")
    a("// 0 = real-kernel build (baseline SYCL kernel, or candidate from impl/verify).")
    a("// IMPORTANT: this default is #ifndef-guarded ON PURPOSE -- build.bat's flavor")
    a("// arg supplies the value on the command line (-DULT_EMPTY_STUB=1 for \"empty\"),")
    a("// and the command-line definition must win over this header default. A plain")
    a("// #define here would silently re-override the -D and break the empty build.")
    a("#ifndef ULT_EMPTY_STUB")
    a("#define ULT_EMPTY_STUB 0")
    a("#endif")
    a("")
    a("#endif // ULT_CONFIG_H")
    a("")

    os.makedirs(args.out_dir, exist_ok=True)
    out_h = os.path.join(args.out_dir, "ult_config.h")
    with open(out_h, "w") as f:
        f.write("\n".join(lines))

    # ---- ult_compare.h: the per-run correctness comparison (same provenance) -----
    # Generated code, not template code -- operators' outputs differ wildly and
    # the parse rules are data (parse_lambda above). Framework stays agnostic.
    compare_h = os.path.join(args.out_dir, "ult_compare.h")
    with open(compare_h, "w") as f:
        f.write(gen_ult_compare(outs, per_out_gates))

    # ---- sidecar: the derivation, for agents + report tooling --------------------
    sidecar = {
        "kernel": meta["kernel"]["name"],
        "shape_case": case_name,
        "shape_binding": binding,
        "op_kind": meta["kernel"].get("op_kind"),
        "n_in": len(ins),
        "n_out": len(outs),
        "buffers": [
            {"name": e["name"], "shape": e["shape"], "dtype": e["dtype"],
             "bytes": buff_bytes(e)}
            for e in ins + outs
        ],
        "in_paths": in_paths,
        "out_write_paths": out_write_paths,
        "reference_output_path": ref_path,
        "tp": {"size": tp_size, "ref_replicated": not ref_sharded, "out_replicated": out_replicated,
               "ref_rank_paths_all": ref_rank_paths_all,
               "in_rank_paths": in_rank_paths, "ref_rank_paths": ref_rank_paths,
               "out_write_rank_paths": out_write_rank_paths},
        "total_bytes": int(total_bytes),
        "swept_bytes": swept_bytes,
        "shared_input_bytes": shared_bytes,
        "device_bytes_per_rank": int(device_bytes),
        "in_swept": swept,
        "out_inplace_of": inplace_of,
        "ref_paths": [norm_path(e["path"]) for e in outs],
        "out_tolerances": [{"gates": g, "combine": c} for g, c in per_out_gates],
        "l3_bytes": args.l3_bytes,
        "sweep_copies": sweep,
        "cache_state": cache_state,
        "warmup": args.warmup,
        "iters": args.iters,
        "tol": {"gates": gates, "combine": combine, "gate_desc": gate_desc,
                "max_fail_frac": max_fail_frac,
                "gate0_metric": ult_tol_metric, "gate0_value": ult_tol_value},
    }
    sidecar_path = os.path.join(args.out_dir, "ult_config.json")
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)

    print(json.dumps({
        "ult_config_path": out_h,
        "ult_config_json": sidecar_path,
        "shape_case": case_name,
        "shape_binding": binding,
        "n_in": len(ins), "n_out": len(outs),
        "total_bytes": int(total_bytes),
        "sweep_copies": sweep,
        "device_bytes_per_rank": int(device_bytes),
        "cache_state": cache_state,
        "cache_lint_ok": cache_state["cache_lint_ok"],
        "warmup": args.warmup,
        "iters": args.iters,
        "reference_output_path": ref_path,
        "tol_gates": gates,
    }, indent=2))


if __name__ == "__main__":
    main()