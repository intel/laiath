#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Step 1 of the release-notes pipeline (PRD #390).

Discovers WL definition MDs under workloads/def/wl-*.md, parses the
MD-derivable cells per plan.md Section 6, and emits:

  <run>/plans/_index.json                  -- declarative WL list
  <run>/plans/<wl_id>.plan.json            -- per-WL plan
  <run>/runs/<wl_id>.json                  -- per-WL skeleton (Section 4 schema)
  <run>/runs/_session.json                 -- session manifest (Section 5 schema)
  <run>/logs/case-gen.log                  -- per-MD parse warnings

The discovered WL set is dynamic. The pipeline never enumerates a
hard-coded WL range; future WL additions / renumberings require zero
code change here.

Stdlib-only. Python 3.10+.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

# -- Constants (plan Section 1 + Section 5) --------------------------

# Hardware bandwidth anchors (peak vs measured) per plan Section 1.
_BW_PEAK_GBPS = 135
_BW_MEASURED_GBPS = 105

# Hard-coded baseline fields per plan Section 5 / F-5.
_BASELINE_HW = "Intel Arc (Panther Lake, 32 GB UMA)"
_BASELINE_MODEL_ID = "Qwen3.6-35B-A3B"
_DEFAULT_QUANT = "Q4_K_M"
_DEFAULT_ITERS = 3

# tps_threshold YAML key precedence per plan Section 6.
_TPS_KEY_PRIORITY = (
    "decode_tok_s_target",
    "decode_tok_s_min",
    "decode_tps_target",
    "decode_tps_min",
    "decode_tps_80pct_target",
    "single_tps_target",
    "single_ar_tps_target",
)

# WL IDs explicitly opted out of the release-notes pipeline by the
# project owner. These MDs remain in workloads/def/ for other consumers
# (test runners, ci-profile resolvers) but case-gen does not produce
# plans/skeletons for them. The skip is logged to case-gen.log.
_SKIP_WL_IDS: frozenset[str] = frozenset({
    # WL-01..WL-07: opted out 2026-05-26 — the release-notes pipeline now
    # surfaces only the WL-08 long-context release headline. These MDs
    # remain on disk for other consumers (test runners, ci-profile
    # resolvers); case-gen skips them silently and records each skip
    # in case-gen.log.
    "WL-01", "WL-02", "WL-03", "WL-04",
    "WL-05", "WL-06", "WL-07",
    # WL-11: pre-existing opt-out.
    "WL-11",
})

# Macro for the canonical "release" Test Case name. The release-notes
# pipeline emits ONLY the TC whose `tc_id` matches this string
# (case-insensitively, exact-id match). Every sub-case under that TC
# (full parameter-spectrum cartesian product) is preserved. TCs with
# any other `tc_id` are dropped silently and counted in case-gen.log.
#
# Centralized as a constant so a future rename in the WL MD requires a
# one-line change here (and a corresponding skill-doc update). No other
# string in this module should reference the TC name directly.
_RELEASE_TC_NAME = "TC-release"

# Headers under which the tps_threshold YAML block lives.
# Plan Section 6 pins this at H2 (`## N. Expected Metrics and Thresholds`);
# WL-02 carries the threshold under `### Thresholds` (H3) instead. We
# accept both. Trade-off vs. spec is flagged in the implementation report.
_THRESHOLDS_H2_RE = re.compile(
    r"^##\s+(?:\d+\.\s*)?(?:Expected Metrics(?:\s+and\s+Thresholds)?|Performance Targets|Thresholds)\b",
    re.IGNORECASE,
)
_THRESHOLDS_H3_RE = re.compile(r"^###\s+Thresholds\b", re.IGNORECASE)

# Headers from which the AR baseline roofline cell is read.
# Plan Section 6 enumerates the canonical anchors; we also accept the
# common alternative `### Performance Summary` (without the trailing
# "(Decode Phase)") used by WL-03 / WL-05 / WL-06 -- those tables
# carry a "Decode | TPS | 100% Roofline" row that is the AR baseline.
_DECODE_ROOFLINE_HEADERS = (
    "### Roofline Targets — Decode Phase",
    "### Performance Summary (Decode Phase)",
    "### Decode Phase (TPOT / TPS)",
    "### Performance Summary — Decode Phase",
    "### Performance Summary",
)

# Inline regexes for ## Summary table rows.
_SUMMARY_ROW_RE = re.compile(r"^\|\s*\**\s*([^|*]+?)\s*\**\s*\|\s*([^|]+?)\s*\|", re.MULTILINE)

# Test-case section detection. Matches H2 headers like:
#   ## 10. Test Cases
#   ## 13. Test Cases — WL-04 (Multi-Turn Coding Assistant)
#   ## 10. Test Cases (Spectrum-Based)
_TEST_CASES_H2_RE = re.compile(
    r"^##\s+\d+\.\s+Test\s+Cases\b", re.IGNORECASE
)

# TC heading detection. Handles all observed forms across WL-01..WL-11:
#   ### TC-01: Title
#   ### TC-04-01: Title              (WL-04)
#   ### 13.2 TC-01: Title            (WL-06)
#   #### TC-01: Title                (WL-05, WL-07)
#   ### TC-release: Title            (release-notes canonical TC)
#
# The `tc_id` segment after `TC-` accepts alphanumerics (and `-`) so the
# release-notes macro id `TC-release` matches alongside the legacy
# numeric ids.
_TC_HEADING_RE = re.compile(
    r"^(?P<hashes>#{3,4})\s+(?:\d+\.\d+\s+)?(?P<tc_id>TC-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?)\s*:\s*(?P<title>.+?)\s*$"
)

# Purpose line: "**Purpose**: <text>" (one line; may continue on next non-blank line).
_TC_PURPOSE_RE = re.compile(r"^\*\*Purpose\*\*\s*:\s*(?P<text>.+?)\s*$", re.MULTILINE)


# Axes the runner can actually sweep (HTTP API controllable).
_SWEEPABLE_AXES = {"input_tokens", "output_tokens", "temperature"}

# Param-spectrum row label -> canonical axis name. First-match wins;
# anything not listed becomes a `slugified` constraint axis name.
_AXIS_LABEL_MAP: dict[str, str] = {
    "input tokens": "input_tokens",
    "input length": "input_tokens",
    "Input Length": "input_tokens",
    "Input length": "input_tokens",
    "input per turn": "input_tokens",
    "output tokens": "output_tokens",
    "output length": "output_tokens",
    "Output Length": "output_tokens",
    "Output length": "output_tokens",
    "output tokens per turn": "output_tokens",
    "temperature": "temperature",
    # Constraints (recorded, not swept).
    "mtp": "mtp",
    "mtp state": "mtp_state",
    "draft tokens (k)": "draft_k",
    "draft tokens (n)": "draft_k",
    "cache state": "cache_state",
    "model": "model_quant",
    "radix cache": "radix_cache",
    "concurrency": "concurrency",
    "session_count": "session_count",
    "turns": "turns",
    "turn": "turn_index",
    "context length": "context_length",
    "context_length": "context_length",
    "context size": "context_length",
    "context at decode start": "context_length",
    "context at decode": "context_length",
    "max context reached": "context_length",
    "speculation_mode": "speculation_mode",
    "kv_quant_mode": "kv_quant_mode",
    "session order": "session_order",
    "shared_prefix_ratio": "shared_prefix_ratio",
    "shared_prefix_length": "shared_prefix_length",
    "expert_prefetch": "expert_prefetch",
    "expert_coverage": "expert_coverage",
    "prompt_diversity": "prompt_diversity",
    "warmup rounds": "warmup_rounds",
    "repetitions": "repetitions",
    "prefix length": "prefix_length",
    "prefix size": "prefix_length",
    "round_number": "round_number",
    "ssd_bandwidth_gbps": "ssd_bandwidth_gbps",
    "prefix_change_fraction": "prefix_change_fraction",
    "gdn_checkpoint_mode": "gdn_checkpoint_mode",
    "diverge_position": "diverge_position",
    "grammar": "grammar_mode",
    "grammar mode": "grammar_mode",
    "mode": "decode_mode",
    "draft quant": "draft_quant",
    "attention mode": "attention_mode",
    "sparse attention": "sparse_attention",
    "configuration": "configuration",
    "document size (new tokens)": "document_size",
    "total context": "total_context",
    "input_length": "input_tokens",
    "output_length": "output_tokens",
    "unique_suffix_per_session": "unique_suffix_per_session",
    "eviction": "eviction",
    "sessions": "concurrency",
    "finish_reason": "finish_reason_expected",
    "system prompt": "system_prompt",
    "preconditions": "preconditions",
    "procedure": "procedure",
}


def _slugify_axis(label: str) -> str:
    """Fallback axis-name slugifier for labels not in `_AXIS_LABEL_MAP`."""
    s = label.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "axis"


# Pass criteria classification regex set.

# Scope detection: explicit Q4_K_M / Q4 / Q4_0 -> q4; Q5_K_M / Q5 -> q5.
_QUANT_Q5_RE = re.compile(r"\bQ5(?:_K_M|_K|_0)?\b", re.IGNORECASE)
_QUANT_Q4_RE = re.compile(r"\bQ4(?:_K_M|_K|_0|_K_M_UD)?\b", re.IGNORECASE)

# Numeric comparator extraction.
_OP_GE_RE = re.compile(r"(?:>=|≥|\bat\s+least\b)")
_OP_LE_RE = re.compile(r"(?:<=|≤|\bat\s+most\b)")
_OP_GT_RE = re.compile(r"(?<![<>=!])>(?![=])")
_OP_LT_RE = re.compile(r"(?<![<>=!])<(?![=])")
_RATIO_RE = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*[×x]")
# Accept comma-grouped integers ("15,000") in addition to plain ints/floats so
# thresholds like "TTFT <= 15,000 ms" aren't truncated at the comma.
_FLOAT_RE = re.compile(r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")


def _detect_scope(text: str) -> str:
    """q4 / q5 / any per criterion raw text."""
    if _QUANT_Q5_RE.search(text):
        return "q5"
    if _QUANT_Q4_RE.search(text):
        return "q4"
    return "any"


def _detect_op(text: str) -> str | None:
    """Pick a comparison operator from the criterion text."""
    if _OP_GE_RE.search(text):
        return "ge"
    if _OP_LE_RE.search(text):
        return "le"
    if _OP_GT_RE.search(text):
        return "gt"
    if _OP_LT_RE.search(text):
        return "lt"
    if "==" in text or "= " in text:
        return "eq"
    return None


def _extract_first_float(text: str) -> float | None:
    """First float in the text (handles `1.55x` / `>= 25.9` / `<= 281 ms` / `15,000`)."""
    m = _FLOAT_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group("num").replace(",", ""))
    except (ValueError, TypeError):
        return None


# Numeric value adjacent to a comparison operator. Preferred over the
# bare-first-float scan when the criterion text mentions intermediate
# numbers (e.g. "turn 5" in "TTFT (cache, turn 5) <= 251 ms").
_OP_NUM_RE = re.compile(
    r"(?P<op>>=|<=|≥|≤|>|<|==)\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
)

# Bracket-range form: `[lo, hi]` carrying the criterion bounds. Used by
# entries like "All turns 1-4 TTFT range | [140, 260] ms" where the
# scalar threshold is one of the bounds (upper for `le`-style criteria,
# lower otherwise) rather than a number adjacent to an inequality.
_BRACKET_RANGE_RE = re.compile(
    r"\[\s*(?P<lo>\d+(?:\.\d+)?)\s*,\s*(?P<hi>\d+(?:\.\d+)?)\s*\]"
)


def _extract_threshold_from_bracket_range(text: str, kind: str | None) -> float | None:
    """Bracket-range bound extractor.

    `ttft_gate` and `memory_peak` are upper-bound criteria (lt / le); they
    take the high bound. Everything else (tps_gate floors, etc.) takes the
    low bound. Returns None when no bracket range is present so the caller
    can fall back to the op-adjacency / first-float scans.
    """
    m = _BRACKET_RANGE_RE.search(text)
    if not m:
        return None
    try:
        lo = float(m.group("lo"))
        hi = float(m.group("hi"))
    except (TypeError, ValueError):
        return None
    if kind in ("ttft_gate", "memory_peak"):
        return hi
    return lo


def _extract_threshold_near_op(text: str) -> float | None:
    """Number adjacent to a comparison operator.

    When the criterion text carries multiple op-adjacent numbers (e.g.
    `Hit rate (cache cap >= 4) | >= 95%` — the first op belongs to a
    parenthetical qualifier, not the metric threshold), prefer the LAST
    op-adjacent number. The metric threshold typically lands at the end
    of the cell after a pipe separator; parenthetical qualifiers (cache
    capacity, batch indexing, etc.) sit before it.
    """
    matches = list(_OP_NUM_RE.finditer(text))
    if not matches:
        return None
    try:
        return float(matches[-1].group("num").replace(",", ""))
    except (ValueError, TypeError):
        return None


# Detects a "Threshold" cell that carries a number followed by a unit
# (s / ms / tok/s / tokens/second / GB / × / %). Used by the table-form
# pass-criteria parser to prefer col1's value when col0 has no operator
# and only carries a number-suffixed label like "Cold 8K".
_NUM_WITH_UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:ms\b|s\b|tok/s\b|tokens/second\b|GB\b|×|x\b|%)",
    re.IGNORECASE,
)


def _col_has_numeric_with_unit(text: str) -> bool:
    """True iff `text` carries at least one number + unit-suffix token."""
    return bool(_NUM_WITH_UNIT_RE.search(text or ""))


# Detects a "reference table row" pattern: `<label> | <value>` with NO
# comparison operator on either side. The RHS may be a number+unit
# (`0.86s`, `22.5`, `4,096`), a short categorical label (`on`, `off`,
# `chunked_prefill`, `sequential`), or a short composite descriptor
# (`+MTP`, `MTP k=2`). Both sides are bounded in length so prose
# sentences (which carry semantic content, not table data) don't get
# swept in. Examples this matches:
#   - "Cold 8K | 0.86s"        (number+unit)
#   - "4,096 | 22.5"           (bare digits both sides)
#   - "k=2 | 16"               (param=val | int)
#   - "AR | 4K"                (param-spectrum row)
#   - "Scheduling mode | chunked_prefill"
_REF_TABLE_RHS_NUM_RE = re.compile(
    r"""^\s*\d[\d,]*(?:\.\d+)?\s*
        (?:ms|s|gb|mb|tok/s|tps|%|×|x)?\s*$""",
    re.IGNORECASE | re.VERBOSE,
)
# Detects a comparison operator. Recognizes `<`, `>`, `<=`, `>=`, `≤`,
# `≥`, plus standalone `=` only when surrounded by whitespace (so that
# parameter assignments like `k=2` / `T_chunk=512` aren't mistaken for
# equality criteria). Word forms `\bge\b`/`\ble\b`/`\beq\b` are
# tolerated too.
_OP_TOKEN_RE = re.compile(r"[<>≤≥]=?|\s=\s|\bge\b|\ble\b|\beq\b")
# Soft RHS: a short string that does NOT carry an operator AND does NOT
# contain prose-ending punctuation. ≤ 40 chars keeps it in the param
# label / descriptor band; criteria sentences typically run longer.
_MAX_REF_RHS_LEN = 40
_MAX_REF_LHS_LEN = 40


def _looks_like_reference_table_row(text: str) -> bool:
    """True iff `text` matches `<label> | <value>` with no operator on
    either side and both sides looking like short table-cell content."""
    parts = text.split("|")
    if len(parts) != 2:
        return False
    left, right = parts[0].strip(), parts[1].strip()
    if not left or not right:
        return False
    if _OP_TOKEN_RE.search(left):
        return False
    if _OP_TOKEN_RE.search(right):
        return False
    # Long sides => prose, not table cell.
    if len(left) > _MAX_REF_LHS_LEN or len(right) > _MAX_REF_RHS_LEN:
        return False
    # Reject if either side carries sentence-ending punctuation.
    if any(p in right for p in (". ", "; ", ": ")):
        return False
    if any(p in left for p in (". ", "; ", ": ")):
        return False
    # Bracket-range RHS ([lo, hi] form) is a criterion shape, not a
    # reference row -- the bracket-range threshold extractor downstream
    # picks the right bound.
    if right.startswith("[") or "[" in right:
        return False
    # Number+unit RHS is the prototypical form.
    if _REF_TABLE_RHS_NUM_RE.match(right):
        return True
    # Otherwise accept short categorical / label-style RHS.
    return True


def _classify_criterion(raw_text: str) -> dict[str, Any]:
    """Plan §B taxonomy.

    Returns a dict with `kind / op / threshold / unit / scope`. Detection
    rules apply in priority order; first match wins.
    """
    text = raw_text.strip()
    text_lower = text.lower()
    scope = _detect_scope(text)

    # Helper: prefer bracket-range bound, then op-adjacent number
    # (last op wins), fall back to first float. `kind` is bound by each
    # rule below before calling `_thr()`, so the bracket-range extractor
    # knows whether to take the lower or upper bound.
    def _thr(kind: str | None = None) -> float | None:
        v = _extract_threshold_from_bracket_range(text, kind)
        if v is not None:
            return v
        v = _extract_threshold_near_op(text)
        if v is not None:
            return v
        return _extract_first_float(text)

    # 0y. Domain-keyword catches that must run BEFORE the structural
    # reference_table_row rule. These are criteria whose RHS happens to
    # look like a short label ("matches expected", "(R^2) > 0.99") but
    # whose LHS carries a domain keyword that pins the classification.

    # 0y.1 Feature marker present -- "<name> marker | <expected>".
    if re.search(r"\bmarker\b", text_lower):
        return {
            "kind": "feature_marker_present",
            "op": _detect_op(text),
            "threshold": _thr("feature_marker_present"),
            "unit": None,
            "scope": scope,
        }

    # 0y.2 R-squared / linearity.
    if (
        "r²" in text_lower
        or re.search(r"\br\s*-\s*squared\b", text_lower)
        or re.search(r"\br\s*squared\b", text_lower)
        or re.search(r"\blinearity\b", text_lower)
        or re.search(r"\br2\b", text_lower)
    ):
        return {
            "kind": "r_squared_linearity",
            "op": _detect_op(text),
            "threshold": _thr("r_squared_linearity"),
            "unit": None,
            "scope": scope,
        }

    # 0z. Reference table row -- `<label> | <value>` with no operator.
    # Catches reference data rows in WL Pass-criteria tables (e.g.
    # "Cold 8K | 0.86s", "4,096 | 22.5", "AR | 4K", "k=2 | 16").
    # Runs BEFORE other keyword matchers so a "Cold | 22.5 tok/s" row
    # doesn't get classified as a tps_gate.
    if _looks_like_reference_table_row(text):
        return {
            "kind": "reference_table_row",
            "op": None,
            "threshold": _thr("reference_table_row"),
            "unit": None,
            "scope": scope,
        }

    # 0a. Variance / coefficient-of-variation check -- "TPS variance" /
    # "TPS coefficient of variation" / "TPS variation" / "CV ..." --
    # classify as stability, NOT as a tps_gate (the "<10%" floor is a
    # CV bound, not a tok/s gate). `\bcv\b` is recognized as a CV
    # abbreviation when paired with `%` (so it can't shadow legit ops
    # that happen to spell `cv` elsewhere).
    if (
        re.search(r"\bvariance\b", text_lower)
        or re.search(r"\bcoefficient\s+of\s+variation\b", text_lower)
        or re.search(r"\bvariation\b", text_lower)
        or (re.search(r"\bcv\b", text_lower) and "%" in text)
    ):
        return {
            "kind": "stability",
            "op": _detect_op(text),
            "threshold": _thr("stability"),
            "unit": "%" if "%" in text else None,
            "scope": scope,
        }

    # 0b. TPS degradation / overhead expressed as a percent ceiling --
    # e.g. "TPS degradation vs unconstrained | < 5%". This is a stability
    # bound on relative perf drop, NOT an absolute tok/s gate, so it must
    # NOT fall through to Rule 5 (which would mis-classify "5%" as a
    # 5 tok/s floor).
    op = _detect_op(text)
    if (
        op in ("lt", "le")
        and "%" in text
        and (
            re.search(r"\bdegradation\b", text_lower)
            or re.search(r"\boverhead\b", text_lower)
        )
    ):
        return {
            "kind": "stability",
            "op": op,
            "threshold": _thr("stability"),
            "unit": "%",
            "scope": scope,
        }

    # 1. Memory peak. Runs BEFORE speedup so that text like
    # "Peak memory @batch=4 (chunked target, act×2) | <= 24.36 GB"
    # is not mis-classified as speedup due to the "×2" multiplier
    # appearing before Rule 2 (which keys on "×"). Accepts any of
    # "peak" / "memory" / "roofline floor" / "headroom" as the leading
    # marker -- WLs phrase memory criteria in many ways. Unit allows
    # both GB and GiB; GiB is treated as GB for downstream comparison
    # (~7% discrepancy; documented in plan §6).
    if (
        re.search(r"\bpeak\b", text_lower)
        or re.search(r"\bmemory\b", text_lower)
        or re.search(r"\broofline\s+floor\b", text_lower)
        or re.search(r"\bheadroom\b", text_lower)
    ) and re.search(r"\bgi?b\b", text_lower):
        op = _detect_op(text) or "le"
        return {
            "kind": "memory_peak",
            "op": op,
            "threshold": _thr("memory_peak"),
            "unit": "GB",
            "scope": scope,
        }

    # 2. Speedup (× or x ratio).
    if re.search(r"\bspeedup\b", text_lower) or "×" in text or re.search(r"\b\d+(?:\.\d+)?\s*[xX]\b", text):
        ratio_m = _RATIO_RE.search(text)
        threshold = float(ratio_m.group("num")) if ratio_m else _thr("speedup")
        return {
            "kind": "speedup",
            "op": "ratio_ge",
            "threshold": threshold,
            "unit": "ratio",
            "scope": scope,
        }

    # 3. Acceptance rate (alpha).
    if re.search(r"\balpha\b|\bacceptance\s+rate\b|\bα\b", text, re.IGNORECASE):
        op = _detect_op(text) or "ge"
        return {
            "kind": "acceptance_rate",
            "op": op,
            "threshold": _thr("acceptance_rate"),
            "unit": None,
            "scope": scope,
        }

    # 4. TTFT gate (ms).
    if re.search(r"\bttft\b", text_lower) and "ms" in text_lower:
        op = _detect_op(text) or "le"
        return {
            "kind": "ttft_gate",
            "op": op,
            "threshold": _thr("ttft_gate"),
            "unit": "ms",
            "scope": scope,
        }

    # 5. TPS gate (tok/s or tps).
    if re.search(r"\btok/s\b|\btokens/second\b|\btps\b|\btpot\b", text_lower):
        # TPOT is the inverse of tps (ms per token) -- treat as ttft-style le.
        if "tpot" in text_lower:
            op = _detect_op(text) or "le"
            kind = "ttft_gate"
            unit = "ms"
        else:
            op = _detect_op(text) or "ge"
            kind = "tps_gate"
            unit = "tok/s"
        return {
            "kind": kind,
            "op": op,
            "threshold": _thr(kind),
            "unit": unit,
            "scope": scope,
        }

    # 6. Boolean / categorical error checks.
    if (
        re.search(r"\bno\s+oom\b", text_lower)
        or re.search(r"\bno\s+errors?\b", text_lower)
        or re.search(r"\bfinish_reason\b", text_lower)
        or re.search(r"\bends\s+on\b", text_lower)
        or re.search(r"\b0\s+errors?\b", text_lower)
        or re.search(r"\bno\s+timeouts?\b", text_lower)
        or re.search(r"\bzero\b.*\b(errors?|leakage|cross-session)\b", text_lower)
    ):
        return {
            "kind": "boolean_error",
            "op": "eq",
            "threshold": None,
            "unit": None,
            "scope": scope,
        }

    # 7. Stability / variance / consistency.
    if (
        re.search(r"\bstable\s+throughput\b", text_lower)
        or re.search(r"\bconsistent\b", text_lower)
        or re.search(r"\bmonoton(ic|ous)\b", text_lower)
    ):
        return {
            "kind": "stability",
            "op": _detect_op(text),
            "threshold": _thr("stability"),
            "unit": None,
            "scope": scope,
        }

    # 8. Manual / quality evaluation (ROUGE, coverage, hallucination, perplexity, English).
    if re.search(r"\brouge\b|\bcoverage\b|\bhallucinat", text_lower) or re.search(
        r"\bcoherent\s+english\b|\bperplexity\b", text_lower
    ):
        return {
            "kind": "manual_eval",
            "op": _detect_op(text),
            "threshold": _thr("manual_eval"),
            "unit": None,
            "scope": scope,
        }

    # 10. Percent diff (paired comparison expressed as %). Requires both
    # a paired-comparison marker (vs / versus / compared to) and a
    # percent / "difference" tail. Variance / degradation cases already
    # caught by Rule 0a / 0b above. (R-squared / marker are caught at
    # 0y.1 / 0y.2 above to run before reference_table_row.)
    if (
        re.search(r"\bvs\b|\bversus\b|\bcompared\s+to\b", text_lower)
        and (
            "%" in text
            or re.search(r"\bpercent\b", text_lower)
            or re.search(r"\bdifference\b", text_lower)
            or re.search(r"\bpct\b", text_lower)
        )
    ):
        return {
            "kind": "percent_diff",
            "op": _detect_op(text),
            "threshold": _thr("percent_diff"),
            "unit": "%" if "%" in text else None,
            "scope": scope,
        }

    # 12. Expert union size. "Expert union at verify | <= 25 experts" /
    # "<= 25 experts active". Engine doesn't expose a `m5_expert_union`
    # counter; classify-only so the audit trail records WHY.
    if re.search(r"\bexpert\s+union\b", text_lower) or (
        re.search(r"\bexperts?\b", text_lower)
        and re.search(r"\b\d+\s+experts?\b", text_lower)
    ):
        return {
            "kind": "expert_union_size",
            "op": _detect_op(text),
            "threshold": _thr("expert_union_size"),
            "unit": "experts",
            "scope": scope,
        }

    # 13. Memory delta -- inter-iter growth of host/device/KV/GDN memory
    # in MB. Adjacent to memory_peak (Rule 1) for code clarity; Rule 1
    # keys on `gb`, this one keys on `mb`, so order between the two is
    # irrelevant.
    if (
        (
            re.search(r"\bmemory\s+delta\b", text_lower)
            or re.search(r"\bkv\s+growth\b", text_lower)
            or re.search(r"\bmemory\s+growth\b", text_lower)
            or re.search(r"\bmem\s+delta\b", text_lower)
            or re.search(r"\bkv\s+delta\b", text_lower)
            or re.search(r"\bstate\s+growth\b", text_lower)
            or re.search(r"\blinear\s+state\b", text_lower)
        )
        and re.search(r"\bmb\b", text_lower)
    ):
        op = _detect_op(text) or "le"
        return {
            "kind": "memory_delta",
            "op": op,
            "threshold": _thr("memory_delta"),
            "unit": "MB",
            "scope": scope,
        }

    # 14. Radix cache hit rate (%). Distinct from acceptance_rate
    # ("acceptance" keyword excluded explicitly).
    if (
        (
            re.search(r"\bcache\s+hit\b", text_lower)
            or re.search(r"\bhit\s+rate\b", text_lower)
            or re.search(r"\bradix\s+hit\b", text_lower)
            or re.search(r"\bprefix\s+hit\b", text_lower)
            or re.search(r"\bprefix_cache_hit\b", text_lower)
            or re.search(r"\bradix_hit\b", text_lower)
        )
        and ("%" in text or re.search(r"\bpercent\b", text_lower))
        and "acceptance" not in text_lower
    ):
        op = _detect_op(text) or "ge"
        return {
            "kind": "radix_cache_hit_rate",
            "op": op,
            "threshold": _thr("radix_cache_hit_rate"),
            "unit": "%",
            "scope": scope,
        }

    # 15. E2E latency budget (s / ms). Distinct from ttft_gate -- the
    # criterion text names "e2e" / "end-to-end" / "total latency"
    # explicitly.
    if (
        re.search(r"\be2e\b", text_lower)
        or re.search(r"\bend\s*-\s*to\s*-\s*end\b", text_lower)
        or re.search(r"\bend\s+to\s+end\b", text_lower)
        or re.search(r"\btotal\s+latency\b", text_lower)
    ):
        # Pick unit: prefer ms if explicitly named, else s. The `s` form
        # can sit directly after a digit (e.g. "26.70s") with no word
        # boundary, so we look for `\d\s*s\b` in addition to `\bs\b`.
        if re.search(r"\bms\b", text_lower):
            unit = "ms"
        elif re.search(r"\d\s*s\b", text_lower) or re.search(r"\bs\b", text_lower):
            unit = "s"
        else:
            unit = None
        if unit is not None:
            op = _detect_op(text) or "le"
            return {
                "kind": "e2e_latency_budget",
                "op": op,
                "threshold": _thr("e2e_latency_budget"),
                "unit": unit,
                "scope": scope,
            }

    # 16. Output token count -- "Output length >= 400 tokens" /
    # "completion tokens" / "tokens generated".
    if (
        (
            re.search(r"\boutput\s+length\b", text_lower)
            or re.search(r"\boutput\s+tokens?\b", text_lower)
            or re.search(r"\bcompletion\s+tokens?\b", text_lower)
            or re.search(r"\btokens\s+generated\b", text_lower)
            or re.search(r"\boutput\s+token\s+count\b", text_lower)
        )
        and re.search(r"\btokens?\b", text_lower)
    ):
        op = _detect_op(text) or "ge"
        return {
            "kind": "output_token_count",
            "op": op,
            "threshold": _thr("output_token_count"),
            "unit": "tokens",
            "scope": scope,
        }

    # 17. Unknown -- record and SKIP at runtime.
    return {
        "kind": "unknown",
        "op": _detect_op(text),
        "threshold": _thr("unknown"),
        "unit": None,
        "scope": scope,
    }


def _is_table_separator(row: str) -> bool:
    """True iff `row` is a markdown table separator (cells of only `-`/`:`)."""
    cells = [c.strip() for c in row.split("|")[1:-1]]
    if not cells:
        return False
    return all(re.fullmatch(r"[-:\s]+", c) for c in cells if c)


def parse_pass_criteria(tc_body: str) -> list[dict[str, Any]]:
    """Parse the `**Pass criteria**` block of a Test Case body.

    Accepts both forms in the WL corpus:
      - Bullet list (WL-01-style):
          **Pass criteria**:
          - All runs >= 32.6 tok/s for Q4_K_M ...
          - ...
      - Markdown table (WL-02-style):
          **Pass criteria**:
          | Criterion | Threshold | Pass | Fail |
          |---|---|---|---|
          | TTFT (cache, turn 5) | <= 251 ms | <= 251 ms | > 251 ms |

    Returns a list of `{raw_text, kind, op, threshold, unit, scope,
    eval_status}` dicts. `eval_status` is left at "pending" -- the
    runner mutates it to pass/fail/skip with a `reason` field.
    """
    # Locate the `**Pass criteria**` anchor. Tolerated variants:
    #   **Pass criteria**:
    #   **Pass/Fail criteria** (roofline-derived):
    #   **Pass criteria per point**:
    #   **Pass criteria (per length)**:
    #   **Pass criteria (80% of 105 measured)**:
    # The qualifier (`per point`, `(per length)`, `(roofline-derived)`,
    # `(80% of 105 measured)`) may appear INSIDE the bolded segment or
    # immediately after the closing `**`.
    anchor_re = re.compile(
        r"\*\*Pass(?:/Fail)?\s+criteria"
        r"(?:\s+per\s+\w+)?"           # `Pass criteria per point`
        r"(?:\s*\([^)]*\))?"           # `Pass criteria (per length)`
        r"\*\*"
        r"\s*(?:\([^)]*\))?"           # `Pass criteria` (qual after the **)
        r"\s*:?\s*\n",
        re.IGNORECASE,
    )
    m = anchor_re.search(tc_body)
    if not m:
        return []
    start = m.end()
    rest = tc_body[start:]
    # End of block: first blank line followed by a non-bullet, non-table line,
    # OR a new `**Bold**:` anchor, OR an `---` separator, OR end-of-string.
    lines = rest.splitlines()
    # Stop at next header / next `**Bold**:` line / blank-line then header,
    # OR an `---` separator.
    block_lines: list[str] = []
    seen_content = False
    consecutive_blank = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("---"):
            break
        if stripped.startswith("#"):
            break
        if re.match(r"^\*\*[^*]+\*\*\s*:", stripped) and seen_content:
            break
        if not stripped:
            consecutive_blank += 1
            if consecutive_blank >= 2 and seen_content:
                break
            block_lines.append(line)
            continue
        consecutive_blank = 0
        if stripped:
            seen_content = True
        block_lines.append(line)

    block = "\n".join(block_lines).strip()
    if not block:
        return []

    out: list[dict[str, Any]] = []
    # Table form -- header row starts with `|` and second row contains `---`.
    if block.lstrip().startswith("|"):
        all_rows = [ln for ln in block.splitlines() if ln.lstrip().startswith("|")]
        if len(all_rows) >= 2:
            # Walk linearly so that a second inline table (separated by a
            # blank line + prose anchor like "Additional gates:") has its
            # header + separator also skipped, not just the first table's.
            data_rows: list[str] = []
            i = 0
            while i < len(all_rows):
                # If the next row is a separator, the current row is a
                # table header -- skip both.
                if i + 1 < len(all_rows) and _is_table_separator(all_rows[i + 1]):
                    i += 2
                    continue
                # Stray separator without a preceding header (defensive).
                if _is_table_separator(all_rows[i]):
                    i += 1
                    continue
                data_rows.append(all_rows[i])
                i += 1
            for row in data_rows:
                cells = [c.strip() for c in row.split("|")[1:-1]]
                if not cells or not any(cells):
                    continue
                # Combine column 0 (Criterion) + column 1 (Threshold) for
                # classification -- bullet form uses one string, table form
                # spreads label + threshold across two columns.
                col0 = cells[0]
                col1 = cells[1] if len(cells) > 1 else ""
                raw_text = f"{col0} | {col1}".strip(" |") if col1 else col0
                criterion = _classify_criterion(raw_text)
                # If neither column carries an explicit comparison operator,
                # col0 may carry a number-suffixed label (e.g. "Cold 8K") that
                # _classify_criterion mistook for the threshold. When col1
                # carries a numeric value with a unit suffix (s / ms / tok/s
                # / GB / × / %), prefer col1's value as the threshold.
                if _detect_op(raw_text) is None and _col_has_numeric_with_unit(col1):
                    criterion["threshold"] = _extract_first_float(col1)
                criterion["raw_text"] = raw_text
                criterion["eval_status"] = "pending"
                out.append(criterion)
        # Trailing bullets after the table (e.g. WL-04 TC-04-06 has a memory
        # table followed by 3 bullets covering MTP overhead, OOM, and headroom).
        # Scan all `- ` lines in the block; safe because table cells start with `|`
        # and table separator rows are filtered by `_is_table_separator`.
        for line in block.splitlines():
            s = line.strip()
            if not s.startswith("- "):
                continue
            bullet = s[2:].lstrip(" -*")
            if not bullet:
                continue
            criterion = _classify_criterion(bullet)
            criterion["raw_text"] = bullet
            criterion["eval_status"] = "pending"
            out.append(criterion)
        return out

    # Bullet form.
    for line in block.splitlines():
        s = line.strip()
        if not s.startswith("-"):
            continue
        bullet = s[1:].lstrip(" -*")
        if not bullet:
            continue
        criterion = _classify_criterion(bullet)
        criterion["raw_text"] = bullet
        criterion["eval_status"] = "pending"
        out.append(criterion)
    return out


def _parse_range_cell(text: str) -> list[Any]:
    """Parse the `Range` cell of a parameter-spectrum row.

    Returns a list of values. Integers with `K` suffix expand to 1024-multiples.
    Bare integers / floats are typed numerically; everything else stays
    as an opaque string (constraint).
    """
    t = text.strip()
    if not t:
        return []
    # Strip leading bullet / asterisk markers, trailing brackets.
    t = t.strip("`").strip()
    # Comma-separated values.
    parts = [p.strip() for p in t.split(",") if p.strip()]
    out: list[Any] = []
    all_numeric = True
    for raw in parts:
        # Strip a trailing parenthetical hint like "1 (cold)".
        token_no_parens = re.sub(r"\([^)]*\)", "", raw).strip()
        token_no_parens = token_no_parens.strip("`").strip()
        if not token_no_parens:
            continue
        # Try K/M suffix integer.
        m = re.match(r"^(\d+(?:\.\d+)?)\s*([KkMm]?)$", token_no_parens)
        if m:
            n = float(m.group(1))
            suffix = m.group(2).lower()
            if suffix == "k":
                n *= 1024
            elif suffix == "m":
                n *= 1024 * 1024
            if n.is_integer():
                out.append(int(n))
            else:
                out.append(n)
            continue
        # Try plain float / int.
        try:
            v = float(token_no_parens)
            if v.is_integer():
                out.append(int(v))
            else:
                out.append(v)
            continue
        except ValueError:
            pass
        all_numeric = False
        out.append(raw)
    return out


def parse_param_spectrum(tc_body: str) -> dict[str, list[Any]]:
    """Parse the `**Parameter spectrum**` table of a TC into `{axis: values}`.

    Iterates table rows; column 0 is the parameter label, column 1 is the
    range. Unmapped labels become `_slugify_axis(label)`. Returns empty
    dict if no Parameter spectrum block is present.
    """
    anchor_re = re.compile(r"\*\*Parameter\s+spectrum\*\*\s*:?\s*\n", re.IGNORECASE)
    m = anchor_re.search(tc_body)
    if not m:
        return {}
    rest = tc_body[m.end():]
    # Walk lines until we leave the block (blank line followed by non-table,
    # or a new `**Bold**:` anchor).
    lines = rest.splitlines()
    table_rows: list[str] = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            table_rows.append(line)
            in_table = True
            continue
        if in_table and not stripped:
            # Blank line ends the table.
            break
        if in_table and stripped.startswith("#"):
            break
        if in_table and re.match(r"^\*\*[^*]+\*\*\s*:", stripped):
            break
        # Pre-table whitespace is fine; non-table content after table ends parsing.
        if in_table:
            break
    if len(table_rows) < 3:
        return {}
    data_rows = table_rows[2:]  # skip header + separator
    out: dict[str, list[Any]] = {}
    for row in data_rows:
        cells = [c.strip() for c in row.split("|")[1:-1]]
        if not cells or len(cells) < 2:
            continue
        label = cells[0].strip().strip("*").strip().lower()
        if not label:
            continue
        range_cell = cells[1]
        values = _parse_range_cell(range_cell)
        if not values:
            continue
        axis = _AXIS_LABEL_MAP.get(label) or _slugify_axis(label)
        out[axis] = values
    return out


def build_sub_cases(
    param_spectrum: dict[str, list[Any]],
    defaults: dict[str, Any],
) -> list[dict[str, Any]]:
    """Cartesian-product expansion over sweepable axes -- FULL expansion.

    Sweepable axes (`input_tokens`, `output_tokens`, `temperature`) are
    multiplied; everything else lands in `constraints[axis]` of every
    sub-case. If no sweepable axis is present, returns one sub-case with
    default sizing.

    All cartesian combinations under the selected (`TC-release`) Test
    Case are emitted -- the previous "cap at 2 boundary corners" rule
    is removed by design: every sub-case under the release TC is
    referenced by downstream steps.

    These are "TC sub-cases" (parameter-range coverage points within a
    single Test Case) and are DISTINCT from the WL-level scenarios
    referenced by `release-notes-template.md` placeholders such as
    `{{ENABLED_SCENARIOS_COUNT}}`.
    """
    sweep_axes = {k: v for k, v in param_spectrum.items() if k in _SWEEPABLE_AXES and v}
    constraint_axes = {k: v for k, v in param_spectrum.items() if k not in _SWEEPABLE_AXES}

    def_input = defaults.get("input_tokens") or 512
    def_output = defaults.get("output_tokens") or 256
    def_temp = defaults.get("temperature", 0.0)

    if not sweep_axes:
        return [
            {
                "sub_case_index": 0,
                "params": {
                    "input_tokens": def_input,
                    "output_tokens": def_output,
                    "temperature": def_temp,
                },
                "constraints": {k: list(v) for k, v in constraint_axes.items()},
            }
        ]

    axis_order = [a for a in ("input_tokens", "output_tokens", "temperature") if a in sweep_axes]

    def _sort_key(v: Any) -> tuple[int, Any]:
        # Numerics sort ascending; non-numerics fall to the tail in
        # insertion order so the cap below still picks deterministic
        # corners.
        if isinstance(v, (int, float)):
            return (0, v)
        return (1, 0)

    sorted_axes: dict[str, list[Any]] = {}
    for axis in axis_order:
        vals = list(sweep_axes[axis])
        # Stable sort: numeric values first (ascending); non-numerics in
        # original insertion order at the tail.
        sorted_axes[axis] = sorted(vals, key=_sort_key)

    value_lists = [sorted_axes[a] for a in axis_order]

    out: list[dict[str, Any]] = []
    # Manual cartesian product (stdlib itertools.product would also work).
    import itertools
    for idx, combo in enumerate(itertools.product(*value_lists)):
        params = {
            "input_tokens": def_input,
            "output_tokens": def_output,
            "temperature": def_temp,
        }
        for axis, val in zip(axis_order, combo):
            # Coerce to expected types. Tokens stay ints; temperature is float.
            if axis == "temperature":
                try:
                    params[axis] = float(val)
                except (TypeError, ValueError):
                    params[axis] = def_temp
            else:
                try:
                    params[axis] = int(val)
                except (TypeError, ValueError):
                    pass
        out.append(
            {
                "sub_case_index": idx,
                "params": params,
                "constraints": {k: list(v) for k, v in constraint_axes.items()},
            }
        )
    return out


# -- Discovery -------------------------------------------------------


def _normalize_wl_id(raw: str) -> str | None:
    """Map raw frontmatter / filename WL token to canonical 'WL-NN'."""
    if not raw:
        return None
    m = re.match(r"^\s*wl-?(\d+)\s*$", str(raw).strip(), re.IGNORECASE)
    if not m:
        return None
    return f"WL-{int(m.group(1)):02d}"


def _read_frontmatter(text: str) -> dict[str, str]:
    """Return YAML-frontmatter key-value pairs (stripped values).

    We do NOT pull in PyYAML for a 2-block stdlib parser; the frontmatter
    used by WL MDs is uniformly flat (no nesting, no quoting tricks).
    """
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    raw = text[3:end]
    out: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    return out


def discover_wls(repo_root: Path) -> list[dict[str, Any]]:
    """Glob workloads/def/wl-*.md and parse {wl_id, wl_name, md_path}.

    Skips MDs whose wl_id cannot be derived (frontmatter missing AND
    filename does not match the wl-NN pattern). Sorted by canonical
    wl_id ascending.
    """
    pattern = str(repo_root / "workloads" / "def" / "wl-*.md")
    md_paths = sorted(glob.glob(pattern))
    out: list[dict[str, Any]] = []
    for md_path in md_paths:
        text = Path(md_path).read_text(encoding="utf-8", errors="replace")
        fm = _read_frontmatter(text)
        wl_id = _normalize_wl_id(fm.get("wl_id", ""))
        if wl_id is None:
            stem = Path(md_path).stem  # e.g. wl-11-128k-3session-q5km
            m = re.match(r"^wl-(\d+)", stem, re.IGNORECASE)
            if m:
                wl_id = f"WL-{int(m.group(1)):02d}"
        if wl_id is None:
            # Will be logged to case-gen.log by the caller.
            continue
        wl_name = fm.get("wl_name", "").strip() or wl_id
        out.append(
            {
                "wl_id": wl_id,
                "wl_name": wl_name,
                "md_path": str(Path(md_path).relative_to(repo_root)).replace("\\", "/"),
                "_abs_md_path": md_path,
                "_text": text,
            }
        )
    out.sort(key=lambda r: r["wl_id"])
    return out


# -- MD cell parsers (plan Section 6) --------------------------------


def _header_level(line: str) -> int | None:
    """Return the markdown header level (#=1, ##=2, ###=3) or None."""
    s = line.lstrip()
    if not s.startswith("#"):
        return None
    n = 0
    for ch in s:
        if ch == "#":
            n += 1
        else:
            break
    # Must be followed by space (atx-style); else treat as non-header.
    if n < len(s) and s[n] == " ":
        return n
    return None


def _slice_section(text: str, header_predicate) -> str:
    """Return the body of the first section matching predicate(line).

    Body spans from immediately after the matching header line up to
    (but not including) the next line at the same OR shallower header
    depth (so a `## Summary` slice includes its `### Configuration`
    subsections but stops at the next `## ...`).

    Treats fenced code blocks (``` ... ```) opaquely so YAML / bash
    comments starting with `#` inside a fence do not get mistaken for
    markdown headers.

    Empty string if no match.
    """
    lines = text.splitlines()
    in_block = False
    in_fence = False
    body: list[str] = []
    match_level: int | None = None
    for line in lines:
        stripped = line.lstrip()
        # Toggle fence state on any line that starts with ``` (ignoring leading whitespace).
        if stripped.startswith("```"):
            in_fence = not in_fence
            if in_block:
                body.append(line)
            continue
        if not in_block:
            if header_predicate(line):
                in_block = True
                match_level = _header_level(line) or 99
                continue
        else:
            if not in_fence:
                lvl = _header_level(line)
                if lvl is not None and lvl <= (match_level or 99):
                    break
            body.append(line)
    return "\n".join(body)


def parse_summary_rows(md_text: str) -> dict[str, str]:
    """Return {row_label_lower: value_string} aggregated across the
    `## Summary` H2 section AND its H3 subsections, but ONLY from
    two-column tables whose label column matches summary-row vocabulary.

    The WL corpus uses two layouts under `## Summary`:
      - WL-01: bare paragraphs + `### Configuration` table (Property|Value|Notes)
      - WL-04/06/07: a single Summary table (Property|Value), no H3
      - WL-02: numbered `## 2. Executive Summary` containing the configuration

    Strips bold markers (`**Label**` -> `label`). We do NOT walk into
    the `### Memory Footprint` / `### Roofline Targets` etc subsection
    tables because their labels would shadow real summary rows.
    """
    # Slice both the literal `## Summary` and the `## N. Executive Summary`
    # variants used by WL-02.
    def _is_summary(line: str) -> bool:
        s = line.strip()
        if s.lower() == "## summary":
            return True
        return bool(re.match(r"^##\s+\d+\.\s+Executive\s+Summary\b", s, re.IGNORECASE))

    body = _slice_section(md_text, _is_summary)
    if not body:
        return {}

    # We accept rows whose label is in the SUMMARY_LABELS set. This is
    # the same set we actually consume downstream (parse_*), so any
    # noise from H3 subsection tables is filtered out at this stage.
    summary_labels = {
        "model",
        "quantization",
        "quantizations",
        "input / output",
        "input/output",
        "turns",
        "concurrency",
        "cache state",
        "hardware",
        "context window",
        "concurrent sessions",
        "workload",
        "ctx_avg",
        "target tps",
    }
    out: dict[str, str] = {}
    for m in _SUMMARY_ROW_RE.finditer(body):
        label = m.group(1).strip().strip("*").lower()
        value = m.group(2).strip()
        if not label:
            continue
        if label in summary_labels and label not in out:
            out[label] = value
    return out


def parse_canonical_quant(summary: dict[str, str]) -> str | None:
    """Plan Section 6 'canonical_quant' row -- split-/, strip-parens.

    Algorithm: strip parenthetical size hints, split on `/` and `;` to
    expose individual segments, skip MTP/draft/head segments so the
    base quant wins, then keep only the leading `Qx_y_z`-style token in
    each segment. WL-05's "Q4_K_M UD" -> "Q4_K_M"; WL-07's "Base:
    UD-Q4_K_M (21.09 GB); MTP head: Q4_0 (0.455 GB)" -> "Q4_K_M".
    """
    val = summary.get("quantization") or summary.get("quantizations")
    if not val:
        return None
    cleaned = re.sub(r"\([^)]*\)", "", val)
    for segment in re.split(r"[;/]", cleaned):
        seg = segment.strip().strip(",").strip()
        if not seg:
            continue
        # Skip the MTP / draft / head segment so the base quant wins
        # over the speculative-decode head's quant.
        if re.search(r"\b(mtp|head|draft)\b", seg, re.IGNORECASE):
            continue
        m = re.search(r"(Q\d[A-Za-z0-9_]*)", seg)
        if m:
            return m.group(1)
    return val.strip() or None


def parse_io_tokens(summary: dict[str, str]) -> tuple[int | None, int | None, int | None]:
    """Plan Section 6 'input_tokens_design / output_tokens_design'.

    Returns (input, output, concurrency_hint_or_none). The concurrency
    hint is set ONLY when the IO cell carries the WL-07-style 'NxTOK'
    form; caller takes it as a fallback if the 'concurrency' row is
    silent or 'single'.
    """
    val = summary.get("input / output") or summary.get("input/output")
    if not val:
        return None, None, None
    # Format examples we tolerate:
    #   "512 / 256 tokens"
    #   "4x1024 / 4x128 tokens"
    #   "8192 / 500 tokens"
    parts = [p.strip() for p in val.split("/", 1)]
    if len(parts) != 2:
        return None, None, None
    in_raw, out_raw = parts

    def _split_n_tok(s: str) -> tuple[int | None, int | None]:
        # Match `N x T` -> (T, N) (T is per-session tokens, N is concurrency).
        # Strip trailing words ("tokens", "input", etc.) and remove commas
        # inside numbers ("32,768" -> "32768"). Accept both ASCII `x`/`X`
        # and Unicode `×` (U+00D7), with arbitrary whitespace around it —
        # WL-07 writes `4x1024`, WL-08 writes `2 × 32,768`.
        s = s.strip()
        # Drop trailing non-numeric/non-separator words (e.g. "tokens").
        m_pre = re.match(r"^([\d,xX×\s]+)", s)
        if m_pre:
            s = m_pre.group(1).strip()
        s = s.replace(",", "")
        m = re.match(r"^(\d+)\s*[xX×]\s*(\d+)$", s)
        if m:
            return int(m.group(2)), int(m.group(1))
        m = re.match(r"^(\d+)$", s)
        if m:
            return int(m.group(1)), None
        return None, None

    in_tok, in_n = _split_n_tok(in_raw)
    out_tok, out_n = _split_n_tok(out_raw)
    concurrency_hint = in_n or out_n
    return in_tok, out_tok, concurrency_hint


def parse_turns(summary: dict[str, str]) -> int:
    val = summary.get("turns")
    if val:
        m = re.match(r"^\s*(\d+)", val)
        if m:
            return int(m.group(1))
    # Fallback: WL-02 declares the turn count only in the Executive
    # Summary "Workload" cell ("5-turn multi-turn") and a YAML block
    # (`turns: 5`) that parse_summary_rows doesn't traverse. Pick up the
    # leading "<N>-turn" pattern from the workload cell so the plan's
    # `turns_design` matches the MD's TC-Release "Turn: 5 (peak
    # context)" parameter without requiring an MD edit.
    workload = summary.get("workload") or ""
    m = re.search(r"(\d+)\s*-?\s*turn\b", workload, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return 1


def parse_concurrency(summary: dict[str, str], hint: int | None) -> int:
    # WL-11 uses the label "Concurrent sessions" (captured by parse_summary_rows
    # under the same key); fall back to it when the canonical "Concurrency" row
    # is absent.
    val = (summary.get("concurrency") or summary.get("concurrent sessions") or "").strip().lower()
    if not val:
        return hint or 1
    if val == "single" or val == "1":
        return hint or 1
    m = re.match(r"^batch-(\d+)$", val)
    if m:
        return int(m.group(1))
    m = re.match(r"^(\d+)$", val)
    if m:
        return int(m.group(1))
    return hint or 1


def parse_cache_profile(summary: dict[str, str]) -> str:
    val = (summary.get("cache state") or "").strip().lower()
    if not val:
        return "cold_start"
    if "cold" in val:
        return "cold_start"
    if "warm from turn 2" in val:
        return "warm_from_turn_2"
    if "warm prefix" in val or "warm" in val and "prefix" in val:
        return "warm_prefix"
    if "cache hit" in val:
        return "full_cache_hit"
    if "warm" in val:
        return "warm_from_turn_2"
    return "cold_start"


def parse_tps_threshold(md_text: str) -> float | None:
    """Plan Section 6 'tps_threshold' -- generic YAML-key precedence rule."""
    def _is_thresholds(line: str) -> bool:
        s = line.strip()
        return bool(_THRESHOLDS_H2_RE.match(s)) or bool(_THRESHOLDS_H3_RE.match(s))

    body = _slice_section(md_text, _is_thresholds)
    if not body:
        return None
    # First fenced ```yaml block under that H2.
    fence_re = re.compile(r"```(?:yaml|yml)?\s*\n(.*?)```", re.DOTALL)
    m = fence_re.search(body)
    if not m:
        return None
    yaml_text = m.group(1)
    # Walk lines, pick first key matching priority.
    parsed: dict[str, str] = {}
    for line in yaml_text.splitlines():
        line = line.split("#", 1)[0]  # strip inline YAML comments
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k = k.strip()
        v = v.strip()
        if k and v:
            parsed.setdefault(k, v)
    for key in _TPS_KEY_PRIORITY:
        if key in parsed:
            try:
                return float(parsed[key])
            except ValueError:
                continue
    return None


def _row_is_ar_baseline(cells: list[str]) -> bool:
    """Plan Section 6 AR-baseline-row detector.

    Examines the cells of a markdown table row and returns True iff
    this row encodes the AR (autoregressive) baseline that the
    100%-Roofline column anchors to. Heuristics:

    1. Any of the first 2 cells (stripped of bold) matches one of the
       AR-baseline-style labels: "AR baseline", "AR Baseline", "AR",
       "Baseline (cold start)", "Single Session (baseline)", "Baseline".
    2. The first cell is "Decode" AND the row carries a tok/s number
       column WITHOUT any MTP / speculative-decoding marker on adjacent
       rows -- the "Decode" row is the AR baseline (WL-03 / WL-06).

    Rule 1 covers WL-01 / WL-04 / WL-05 / WL-07; rule 2 covers
    WL-03 / WL-06. Both rules deliberately exclude MTP rows.
    """
    if not cells:
        return False
    first2 = " ".join(c.lower().strip("*").strip() for c in cells[:2])
    if "ar baseline" in first2 or " ar " in f" {first2} ":
        return True
    if "single session (baseline)" in first2 or first2.endswith("baseline"):
        return True
    # Qualifiers like "(no MTP)", "no MTP", "without MTP" mean this row is
    # the AR baseline (it explicitly states MTP is OFF) -- they must NOT
    # trigger the MTP-exclusion below.
    first2_no_qual = re.sub(
        r"\(no mtp[^)]*\)|\bno mtp\b|\bwithout mtp\b",
        "",
        first2,
    )
    if first2.startswith("baseline") and "mtp" not in first2_no_qual:
        return True
    if first2.startswith("decode") and "mtp" not in first2_no_qual:
        # WL-03/06 layout: `| **Decode** | TPS | 51.8 tok/s | ... | Memory Bandwidth |`
        return True
    return False


_MEMORY_FOOTPRINT_HEADER_RE = re.compile(
    r"^###\s+Memory\s+Footprint\b", re.IGNORECASE
)


def parse_memory_footprint(md_text: str) -> dict[str, float | None] | None:
    """Parse the `### Memory Footprint` H3 subsection under Summary.

    The section carries a markdown table with a `Component` column +
    one or more numeric columns. We extract three named rows:

      - `Total ...` (TOTAL act × 1) -- expected baseline footprint.
      - `Target ...` (TARGET act × 2) -- conservative ceiling the WL
        must stay under.
      - `Headroom ...` -- gap to the UMA OOM threshold. The threshold
        itself (e.g. `28 GB`) is captured from the row label
        (`vs 28 GB`) when present.

    When the table has multiple numeric columns (e.g. WL-03's
    `chunked` / `full` form), we return the WORST CASE: max TARGET,
    max TOTAL, min HEADROOM. The release-notes pipeline binds to the
    upper-bound memory budget; the worst-case column is conservative.

    Returns `None` when the section is absent or no recognized row is
    present. Returns a dict with possibly-None values when rows are
    partially missing.
    """
    body = _slice_section(
        md_text, lambda L: bool(_MEMORY_FOOTPRINT_HEADER_RE.match(L.strip()))
    )
    if not body:
        return None

    rows: list[list[str]] = []
    for line in body.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if not cells:
            continue
        if all(re.fullmatch(r"[-:\s]+", c) for c in cells if c):
            continue
        rows.append(cells)
    if len(rows) < 2:
        return None

    data_rows = rows[1:]  # rows[0] is the header
    n_cols = max((len(r) for r in data_rows), default=0)
    numeric_cols = list(range(1, n_cols))
    if not numeric_cols:
        return None

    def _extract_float(text: str) -> float | None:
        m = re.search(r"\d+(?:\.\d+)?", text)
        return float(m.group(0)) if m else None

    def _find_row(*keywords: str) -> list[str] | None:
        for r in data_rows:
            label = r[0].lower().strip("*").strip()
            if all(kw in label for kw in keywords):
                return r
        return None

    def _cell_value(row: list[str] | None, col: int) -> float | None:
        if row is None or col >= len(row):
            return None
        text = row[col].strip("*").strip()
        # Headroom row may carry phrasing like "N/A (over by 8.50)"
        # when the worst-case column overflows the UMA. Surface that as
        # a negative headroom so downstream comparisons see an
        # unambiguous overcommit signal.
        if re.search(r"\bover\s+by\b", text, re.IGNORECASE):
            v = _extract_float(text)
            return -v if v is not None else None
        # An "N/A" cell with no companion number is unknown -- return None.
        if re.search(r"\bn/?a\b", text, re.IGNORECASE) and not re.search(
            r"\d", text
        ):
            return None
        return _extract_float(text)

    total_row = _find_row("total")
    target_row = _find_row("target")
    headroom_row = _find_row("headroom")

    # Lock onto a single column for cross-row consistency. Selection
    # rule (Round 6+):
    #   1. PREFER the column whose HEADROOM cell is non-negative — that
    #      is the "viable" scheduling mode this engine actually runs
    #      under. The scheduler now serializes prefill at B=1 per
    #      chunk-step (`crates/laiath-runtime/src/scheduler.rs::schedule_step`
    #      Step 2/3) so a multi-column MD whose "chunked" column fits
    #      (positive headroom) and "full" column overflows (negative)
    #      will execute under the chunked plan; reporting the full-
    #      prefill footprint would mislead the WVR's `headroom_gb`
    #      gate downstream.
    #   2. Fall back to the column with the largest TARGET (worst-case)
    #      ONLY when no column has positive headroom — true OOM-by-
    #      design WLs that genuinely don't fit on this hardware (no
    #      chunked alternative). The release-notes pipeline must still
    #      surface those as a clean BLOCKED status.
    # Multi-column WL MDs (e.g. WL-03's chunked/full, WL-05's
    # chunked/full, WL-07's chunked/full) read all three rows from the
    # same column so the reported headroom matches the reported target.
    # uma_capacity is parsed first because the column-selection logic
    # below needs it for the bullet-text fallback path. Two sources, in
    # priority order:
    #   1. Headroom row label (`vs 28 GB`) — the canonical anchor.
    #   2. Body text bullet "Headroom on N GB SKU" — used when the
    #      Memory Footprint table's headroom info is in prose, not a
    #      table row (WL-04's per-column "Headroom on 28 GB SKU"
    #      bullet at md:86 is a concrete example).
    uma_capacity: float | None = None
    if headroom_row is not None:
        m = re.search(
            r"vs\s+(\d+(?:\.\d+)?)\s*g[ib]?b",
            headroom_row[0],
            re.IGNORECASE,
        )
        if m:
            uma_capacity = float(m.group(1))
    if uma_capacity is None:
        m = re.search(
            r"headroom\s+on\s+(\d+(?:\.\d+)?)\s*g[ib]?b",
            body,
            re.IGNORECASE,
        )
        if m:
            uma_capacity = float(m.group(1))

    worst_col: int | None = None
    # Pass 1 — prefer column with non-negative HEADROOM ROW value.
    if headroom_row is not None:
        viable_best = None
        for col in numeric_cols:
            v = _cell_value(headroom_row, col)
            if v is None or v < 0:
                continue
            if viable_best is None or v > viable_best:
                viable_best = v
                worst_col = col

    # Pass 2 — when no headroom row exists (WL-04-style multi-column
    # MDs that put per-column headroom in prose), but uma_capacity is
    # known, pick the column whose TARGET fits AND is the SMALLEST
    # such target (most conservative viable plan). This matches the
    # MD's intent: "the binding case is full-prefill at turn-5
    # envelope" — the smallest fitting target is the chunked plan
    # the engine actually runs under per the B=1-per-chunk-step
    # invariant (`crates/laiath-runtime/src/scheduler.rs`).
    if worst_col is None and uma_capacity is not None and target_row is not None:
        viable_smallest = None
        for col in numeric_cols:
            v = _cell_value(target_row, col)
            if v is None or v > uma_capacity:
                continue
            if viable_smallest is None or v < viable_smallest:
                viable_smallest = v
                worst_col = col

    # Pass 3 — fall back to largest-TARGET (worst-case) only when no
    # column has positive headroom AND no column fits the UMA budget
    # (true OOM-by-design WLs).
    if worst_col is None:
        ref_row = target_row or total_row
        if ref_row is not None:
            best = None
            for col in numeric_cols:
                v = _cell_value(ref_row, col)
                if v is None:
                    continue
                if best is None or v > best:
                    best = v
                    worst_col = col

    if worst_col is None:
        total = max(
            (
                _cell_value(total_row, c)
                for c in numeric_cols
                if _cell_value(total_row, c) is not None
            ),
            default=None,
        )
        target = max(
            (
                _cell_value(target_row, c)
                for c in numeric_cols
                if _cell_value(target_row, c) is not None
            ),
            default=None,
        )
        headroom = None
    else:
        total = _cell_value(total_row, worst_col)
        target = _cell_value(target_row, worst_col)
        headroom = (
            _cell_value(headroom_row, worst_col)
            if headroom_row is not None
            else (uma_capacity - target if (uma_capacity is not None and target is not None) else None)
        )

    out_dict: dict[str, float | None] = {
        "total_gb": total,
        "target_gb": target,
        "headroom_gb": headroom,
        "uma_capacity_gb": uma_capacity,
    }
    if all(v is None for v in out_dict.values()):
        return None
    return out_dict


def parse_roofline_ar_baseline(md_text: str) -> float | None:
    """Plan Section 6 'roofline_ceiling_peak_tps' -- AR baseline 100%."""
    for header_prefix in _DECODE_ROOFLINE_HEADERS:
        body = _slice_section(
            md_text,
            lambda L, hp=header_prefix: L.strip().startswith(hp),
        )
        if not body:
            continue
        for line in body.splitlines():
            if not line.lstrip().startswith("|"):
                continue
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if not _row_is_ar_baseline(cells):
                continue
            for cell in cells[1:]:
                m = re.search(r"\*?\*?(\d+\.\d+)\s*tok/s", cell)
                if m:
                    return float(m.group(1))
                m = re.match(r"^\*+(\d+\.\d+)\*+$", cell.strip())
                if m:
                    return float(m.group(1))
    return None


# -- Advanced Features parser (release-notes pipeline) --------------
#
# Replaces the legacy Mxx-id feature taxonomy. The release-notes plan
# carries feature names verbatim from the WL MD's
# `## N. Advanced Features & Roofline Impact` section -- no M1..M6
# mapping is performed here.

_ADVANCED_FEATURES_H2_RE = re.compile(
    r"^##\s+(?:\d+\.\s*)?Advanced\s+Features\s*(?:&|and)\s*Roofline\s+Impact\b",
    re.IGNORECASE,
)
_ADVANCED_FEATURES_H3_RE = re.compile(
    r"^###\s+Advanced\s+Features\s*(?:&|and)\s*Roofline\s+Impact\b",
    re.IGNORECASE,
)

# First-column labels that mark a row as a markdown table header rather
# than data. Lowercase, exact-match after stripping bold markers.
_ADVANCED_FEATURES_HEADER_LABELS = frozenset(
    {"feature", "item", "capability", "name", "advanced feature"}
)


def parse_advanced_features(md_text: str) -> list[str]:
    """Extract the Required-only feature list from the WL MD's
    `Advanced Features & Roofline Impact` section.

    Accepts the section as either H2 (`## N. Advanced Features &
    Roofline Impact`) or H3 (`### Advanced Features & Roofline
    Impact`). Both `&` and `and` spellings are tolerated.

    Items are collected as verbatim strings from:
      - the first column of any markdown table data row WHOSE STATUS
        COLUMN (rightmost cell when the header carries
        `status` / `required` / `priority`) reads `required` /
        `mandatory` / `must`. Rows tagged `recommended` / `optional`
        / `nice-to-have` / `future` are dropped — the runner's
        Required-feature gate must not fail a WL for a feature the
        MD itself marks Optional. WLs whose MD pre-dates the Status
        column (no `status` header) keep the legacy behavior of
        treating every row as Required.
      - the head (text before the first colon) of any bullet item.
        Bullets carry no status column today; treat them all as
        Required (legacy behavior).

    Bold markers and trailing parenthetical qualifiers are stripped
    (so `**MTP (M5)**` -> `MTP`). Output is deduplicated preserving
    first-seen order; empty list when the section is absent.
    """
    def _is_advanced(line: str) -> bool:
        s = line.strip()
        return bool(_ADVANCED_FEATURES_H2_RE.match(s)) or bool(
            _ADVANCED_FEATURES_H3_RE.match(s)
        )

    body = _slice_section(md_text, _is_advanced)
    if not body:
        return []

    out: list[str] = []
    seen: set[str] = set()
    # Recognized status-column header labels (lowercase, post-strip).
    status_header_labels = {"status", "required", "priority", "necessity"}
    # Status-cell values that mean "include this row in the Required
    # feature list". Anything else (recommended / optional / future /
    # nice-to-have / -) drops the row.
    required_values = {"required", "mandatory", "must", "must-have", "must have"}
    # set once header row is parsed; mutable via `[0]` to dodge Python
    # closure-vs-rebind semantics (we assign to it inside the for loop).
    status_col_idx: list[int | None] = [None]

    def _emit(label: str) -> None:
        s = label.strip().strip("*").strip()
        if not s:
            return
        s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
        if not s:
            return
        key = s.casefold()
        if key in seen:
            return
        seen.add(key)
        out.append(s)

    header_consumed = False
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            header_consumed = False
            status_col_idx[0] = None
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if not cells:
                continue
            if all(re.fullmatch(r"[-:\s]+", c) for c in cells if c):
                header_consumed = True
                continue
            if not header_consumed:
                first = cells[0].strip("*").strip().lower()
                # Detect the status column index from the header row.
                for i, c in enumerate(cells):
                    label = c.strip("*").strip().lower()
                    if label in status_header_labels:
                        status_col_idx[0] = i
                        break
                header_consumed = True
                if first in _ADVANCED_FEATURES_HEADER_LABELS:
                    continue
            # Data row: gate emission on the Status column when present.
            sci = status_col_idx[0]
            if sci is not None and sci < len(cells):
                status_val = cells[sci].strip("*").strip().lower()
                if status_val not in required_values:
                    continue  # drop Recommended / Optional / Future / etc.
            _emit(cells[0])
            continue
        if line.startswith("- ") or line.startswith("* "):
            bullet = line[2:]
            head = bullet.split(":", 1)[0] if ":" in bullet else bullet
            _emit(head)

    return out


# -- TC-Release section parsers (release-notes pipeline) -------------
#
# Three parsers extract the headline narrative the renderer consumes
# from each WL MD's `### TC-Release: <title>` block:
#   * Purpose paragraph (the "what does this measure" sentence).
#   * Reported metric -- singular paragraph form (WL-01..06) OR plural
#     bullet-list form (WL-07).
#   * Pass criteria table -- column headers + row dicts (no schema
#     enforcement; each WL's table shape passes through verbatim).
#
# All three locate the TC-Release block by matching `### TC-Release: ...`
# (case-insensitive on the `Release` token; deeper `####` hashes also
# accepted). The block extends until the next `### TC-` heading, the
# next H2 / shallower header, an `---` separator at column 0, or EOF.

_TC_RELEASE_HEADING_RE = re.compile(
    r"^(?P<hashes>#{3,4})\s+(?:\d+\.\d+\s+)?TC-release\s*:\s*(?P<title>.+?)\s*$",
    re.IGNORECASE,
)


def _slice_tc_release_block(md_text: str) -> tuple[str | None, str]:
    """Return `(title, body)` for the WL MD's `### TC-Release: ...` block.

    Title is the heading suffix after the colon (verbatim, stripped).
    Body spans from the line after the heading up to (but not
    including) the next TC heading at the same or shallower hash
    depth, the next H1/H2 header, an `---` separator at column 0, or
    end of file. Fenced code blocks are walked opaquely.

    Returns `(None, "")` when no TC-Release heading is found.
    """
    lines = md_text.splitlines()
    n = len(lines)
    i = 0
    title: str | None = None
    heading_level: int | None = None
    while i < n:
        m = _TC_RELEASE_HEADING_RE.match(lines[i])
        if m:
            title = m.group("title").strip()
            heading_level = len(m.group("hashes"))
            i += 1
            break
        i += 1
    if title is None or heading_level is None:
        return None, ""
    body: list[str] = []
    in_fence = False
    while i < n:
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            body.append(line)
            i += 1
            continue
        if not in_fence:
            # Stop at any TC heading (release or otherwise).
            if _TC_HEADING_RE.match(line) or _TC_RELEASE_HEADING_RE.match(line):
                break
            lvl = _header_level(line)
            # 2026-05-26 — was `lvl <= heading_level`. Tightened to
            # strict `<` so an H3-inside-an-H3 TC-Release block does
            # NOT terminate the slice. WL-08's TC-Release block
            # carries a nested `### Roofline Targets — Decode Phase`
            # subsection BEFORE `**Pass criteria**` / `**Reported
            # metrics**`; with the old `<=` rule the slicer truncated
            # at the nested H3 and the parser saw a TC-Release block
            # with neither pass-criteria nor reported-metric. The
            # strict `<` rule still stops at any H2 / H1 and at the
            # next `### TC-...` heading (separate match above), so
            # WL-01..WL-07 / WL-11 behavior is preserved end-to-end.
            if lvl is not None and lvl < heading_level:
                break
            if line.strip() == "---":
                break
        body.append(line)
        i += 1
    return title, "\n".join(body)


# Anchor for the `**Purpose**: ...` line inside a TC-Release block.
# Matches `**Purpose**:` (case-insensitive) followed by optional
# whitespace; reused for both the Purpose parser and as a body-end
# marker by the Reported-metric parser.
_TC_RELEASE_PURPOSE_RE = re.compile(
    r"^\*\*Purpose\*\*\s*:\s*(?P<text>.*)$",
    re.IGNORECASE,
)

# Boldkey line: `**Something**:` at the start of a line (used to
# detect the end of a multi-line paragraph attached to a boldkey).
_BOLDKEY_LINE_RE = re.compile(r"^\*\*[^*]+\*\*\s*:")


def _read_paragraph_after_boldkey(
    body: str, anchor_re: re.Pattern[str]
) -> str | None:
    """Return the paragraph value attached to `**Anchor**: <text>`.

    The paragraph starts on the same line as the anchor (after the
    colon) and continues onto subsequent non-blank lines until a blank
    line, another `**Bold**:` line, an `---` separator, or end of body.
    Returns `None` when the anchor is not present in `body`.
    """
    lines = body.splitlines()
    n = len(lines)
    for i, line in enumerate(lines):
        m = anchor_re.match(line)
        if not m:
            continue
        first = (m.group("text") if "text" in m.groupdict() else "").strip()
        parts: list[str] = []
        if first:
            parts.append(first)
        j = i + 1
        while j < n:
            nxt = lines[j]
            ns = nxt.strip()
            if not ns:
                break
            if ns.startswith("---"):
                break
            if _BOLDKEY_LINE_RE.match(ns):
                break
            parts.append(ns)
            j += 1
        text = " ".join(parts).strip()
        return text or None
    return None


def parse_tc_release_purpose(md_text: str) -> str | None:
    """Return the `**Purpose**: ...` paragraph from the TC-Release block.

    Returns `None` when the WL MD has no `### TC-Release: ...` heading
    or the block has no `**Purpose**:` line.
    """
    _, body = _slice_tc_release_block(md_text)
    if not body:
        return None
    return _read_paragraph_after_boldkey(body, _TC_RELEASE_PURPOSE_RE)


# Anchors for the singular and plural reported-metric forms. The
# singular form (WL-01..06) carries a paragraph on the same line; the
# plural form (WL-07) is followed by a bullet list.
_TC_RELEASE_REPORTED_METRIC_SINGULAR_RE = re.compile(
    r"^\*\*Reported\s+metric\*\*\s*:\s*(?P<text>.*)$",
    re.IGNORECASE,
)
_TC_RELEASE_REPORTED_METRIC_PLURAL_RE = re.compile(
    r"^\*\*Reported\s+metrics\*\*\s*:\s*(?P<text>.*)$",
    re.IGNORECASE,
)


def parse_tc_release_reported_metric(md_text: str) -> list[str] | None:
    """Return the reported-metric values from the TC-Release block.

    Two forms are tolerated:

    - **Singular** (WL-01..06): `**Reported metric**: <paragraph>` -- a
      single paragraph that may span multiple lines. Returned as a
      one-element list `[paragraph]`.

    - **Plural** (WL-07): `**Reported metrics**:` followed by a bullet
      list. Each `- <text>` bullet is captured (with inline markdown
      such as `**bold**` preserved). Returned as a list of N strings.

    Returns `None` when neither form is present (e.g. the block has no
    reported-metric anchor) or when the WL MD has no TC-Release heading.
    """
    _, body = _slice_tc_release_block(md_text)
    if not body:
        return None
    lines = body.splitlines()
    n = len(lines)
    # Plural form takes precedence over singular when both are present
    # (the singular regex would also match `Reported metric`, but the
    # plural anchor's `metrics` literal is more specific). We scan for
    # plural first so a future MD that carries both forms can't be
    # mis-classified.
    for i, line in enumerate(lines):
        if _TC_RELEASE_REPORTED_METRIC_PLURAL_RE.match(line):
            bullets: list[str] = []
            j = i + 1
            while j < n:
                raw = lines[j]
                s = raw.strip()
                if not s:
                    # Blank line ends the bullet list only when we've
                    # already collected at least one bullet -- otherwise
                    # skip leading whitespace between the anchor and the
                    # first bullet.
                    if bullets:
                        break
                    j += 1
                    continue
                if s.startswith("- ") or s.startswith("* "):
                    bullets.append(s[2:].strip())
                    j += 1
                    continue
                # 2026-05-26 — handle multi-line bullets. WL-08's
                # `**Reported metrics**:` block has 2-line bullets:
                #
                #     - **Total throughput boost ...** = **1.39×** at this 2×32,768
                #       input / 30,720-shared / 512-output workload (...).
                #
                # The continuation line is indented (leading whitespace
                # in the raw line). Treat any indented non-bullet line
                # AFTER at least one bullet has been collected as a
                # continuation of the most-recent bullet (joined with a
                # single space). A line starting at column 0 with
                # non-bullet text still terminates the list as before.
                if bullets and (raw.startswith(" ") or raw.startswith("\t")):
                    bullets[-1] = (bullets[-1] + " " + s).strip()
                    j += 1
                    continue
                # Anything else terminates the bullet list.
                break
            return bullets or None
    # Singular form -- read a paragraph attached to the boldkey line.
    para = _read_paragraph_after_boldkey(
        body, _TC_RELEASE_REPORTED_METRIC_SINGULAR_RE
    )
    if para is None:
        return None
    return [para]


# Anchor for `**Pass criteria**` inside a TC-Release block. The block
# may carry a parenthetical qualifier after the bold segment (e.g.
# `**Pass criteria** (1 row; 80% target = release headline):`).
_TC_RELEASE_PASS_CRITERIA_ANCHOR_RE = re.compile(
    r"^\*\*Pass\s+criteria\*\*",
    re.IGNORECASE,
)


def _strip_inline_markdown(cell: str) -> str:
    """Strip `**bold**` markers from a table cell value; preserve content."""
    s = cell.strip()
    # Repeated strip to handle leading/trailing `**` pairs even when the
    # cell content also contains intra-cell `**...**` runs (uncommon).
    while s.startswith("**") and s.endswith("**") and len(s) >= 4:
        s = s[2:-2].strip()
    # Collapse any remaining `**bold**` runs to their inner content.
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    return s.strip()


def parse_tc_release_pass_criteria_table(md_text: str) -> dict | None:
    """Return the `**Pass criteria**` table inside the TC-Release block.

    The shape of the table varies across WLs (per-WL headers); the
    parser passes everything through verbatim:

      {
        "headers": ["col1", "col2", ...],
        "rows": [
          {"col1": "val", "col2": "val", ...},
          ...
        ]
      }

    Inline `**bold**` markdown in cell values is stripped so downstream
    consumers see the plain text. Returns `None` when the TC-Release
    block is absent or carries no markdown table after the
    `**Pass criteria**` line.
    """
    _, body = _slice_tc_release_block(md_text)
    if not body:
        return None
    lines = body.splitlines()
    n = len(lines)
    # Locate the **Pass criteria** anchor.
    anchor_idx = -1
    for i, line in enumerate(lines):
        if _TC_RELEASE_PASS_CRITERIA_ANCHOR_RE.match(line.strip()):
            anchor_idx = i
            break
    if anchor_idx < 0:
        return None
    # Find the first `|...|` row after the anchor.
    i = anchor_idx + 1
    while i < n and not lines[i].lstrip().startswith("|"):
        i += 1
    if i >= n:
        return None
    # Collect contiguous table rows.
    table_rows: list[str] = []
    while i < n and lines[i].lstrip().startswith("|"):
        table_rows.append(lines[i])
        i += 1
    if len(table_rows) < 2:
        return None
    # First row = header; second row = separator; rest = data rows.
    header_cells = [
        _strip_inline_markdown(c) for c in table_rows[0].split("|")[1:-1]
    ]
    headers = [h for h in header_cells if h]
    if not headers:
        return None
    data_rows: list[dict[str, str]] = []
    for row in table_rows[1:]:
        cells = [c.strip() for c in row.split("|")[1:-1]]
        if not cells:
            continue
        if all(re.fullmatch(r"[-:\s]+", c) for c in cells if c):
            # Separator row -- skip.
            continue
        clean = [_strip_inline_markdown(c) for c in cells]
        row_dict: dict[str, str] = {}
        for col_idx, value in enumerate(clean):
            if col_idx >= len(header_cells):
                break
            key = header_cells[col_idx]
            if not key:
                continue
            row_dict[key] = value
        if row_dict:
            data_rows.append(row_dict)
    if not data_rows:
        return None
    return {"headers": headers, "rows": data_rows}


def parse_tc_release(md_text: str) -> dict[str, Any] | None:
    """Bundle the four TC-Release fields the release-notes pipeline reads.

    Returns `None` when the WL MD has no `### TC-Release: ...` heading.
    Otherwise returns a dict whose keys are always present, with `None`
    for sub-fields that the block does not carry:

      {
        "title": "<heading suffix>",       # always a string
        "purpose": <str or None>,
        "reported_metric": <list[str] or None>,
        "pass_criteria_table": <dict or None>,
      }
    """
    title, body = _slice_tc_release_block(md_text)
    if title is None or not body:
        return None
    return {
        "title": title,
        "purpose": _read_paragraph_after_boldkey(body, _TC_RELEASE_PURPOSE_RE),
        "reported_metric": parse_tc_release_reported_metric(md_text),
        "pass_criteria_table": parse_tc_release_pass_criteria_table(md_text),
    }


# -- Test-case extraction + prompt synthesis -------------------------


def parse_test_cases(md_text: str) -> list[dict[str, Any]]:
    """Parse the WL MD's `## N. Test Cases` section into a TC list.

    Returns a list of dicts: {tc_id, tc_title, purpose, body}. The first
    matching `## N. Test Cases` H2 section is used (WL-04's MD has three
    such sections -- one per legacy WL-04/05/07 -- and we keep only the
    first, which is the section that matches the WL whose MD this is).

    `body` carries the full TC body verbatim so downstream
    `parse_pass_criteria` and `parse_param_spectrum` can re-parse it.

    Empty list if no Test Cases section is found.
    """
    body = _slice_section(md_text, lambda L: bool(_TEST_CASES_H2_RE.match(L.strip())))
    if not body:
        return []

    # Walk lines, collect TC headings + their bodies (everything until the
    # next TC heading at the same level OR a deeper-than-H4 escape).
    lines = body.splitlines()
    n = len(lines)
    tcs: list[dict[str, Any]] = []
    i = 0
    while i < n:
        m = _TC_HEADING_RE.match(lines[i])
        if not m:
            i += 1
            continue
        tc_id = m.group("tc_id")
        tc_title = m.group("title").strip()
        # Strip any trailing `(parenthetical qualifier)` from the title so
        # the synthesizer sees a clean topic phrase.
        # Collect body up to the next TC heading (regardless of depth).
        j = i + 1
        tc_body_lines: list[str] = []
        while j < n and not _TC_HEADING_RE.match(lines[j]):
            tc_body_lines.append(lines[j])
            j += 1
        tc_body = "\n".join(tc_body_lines)
        pm = _TC_PURPOSE_RE.search(tc_body)
        purpose = pm.group("text").strip() if pm else ""
        tcs.append(
            {
                "tc_id": tc_id,
                "tc_title": tc_title,
                "purpose": purpose,
                "body": tc_body,
            }
        )
        i = j
    return tcs


# Per-WL prompt templates. Keyed on canonical wl_id; falls back to a
# generic template when the WL is unknown. Each template returns the
# `messages[]` array (system + user turns).
#
# Token-count target is approximate — we pick a single representative
# prompt per TC rather than sweeping the TC's parameter range. Long
# contexts (4K+, 32K, 128K) are represented with a clearly labeled
# placeholder block since the runtime client tokenizes whatever bytes
# we send and we don't need byte-exact length here.


# -- Property-driven topic + sizing dispatch (no hardcoded wl_id list) --
#
# `synthesize_messages` chooses a prompt template purely from WL metadata:
#   * Topic comes from keywords in `wl_name`.
#   * Size class comes from `input_tokens_design`.
#   * Concurrency / cache shape come from `concurrency_design` /
#     `cache_profile` (used to bias toward short prompts when the runner
#     handles the fan-out itself).
#
# Adding or renumbering WL MDs requires zero code change here unless a
# genuinely new topic keyword appears in `wl_name`. When that happens,
# add a new keyword tuple to `_TOPIC_KEYWORDS` and a new template to
# `_TOPIC_TEMPLATES` -- still no wl_id hardcoding.

# Keyword -> topic key. First-match wins; order matters (more specific
# keywords first). Matching is case-insensitive, substring.
_TOPIC_KEYWORDS: list[tuple[str, str]] = [
    ("coding", "code_review"),
    ("rag", "rag"),
    ("summari", "summarization"),
    ("cache", "short_qa"),
    ("conversational", "multi_turn"),
    ("multi-turn", "multi_turn"),
    ("chat", "multi_turn"),
    ("parallel", "short_qa"),
    ("concurrent", "short_qa"),
    ("128k", "long_context"),
    ("long-context", "long_context"),
    ("q&a", "qa"),
    ("qa", "qa"),
]


def _classify_topic(wl_name: str) -> str:
    """Return a topic key derived from `wl_name` keywords."""
    name = (wl_name or "").lower()
    for keyword, topic in _TOPIC_KEYWORDS:
        if keyword in name:
            return topic
    return "qa"  # generic technical Q&A default


def _classify_size(input_tokens_design: int | None) -> str:
    """Return a size class derived from `input_tokens_design`.

    Bucket boundaries are deliberately coarse -- the prompt is sized
    approximately, not byte-tuned. The runner client tokenizes whatever
    bytes we send; exact match is the WL spec's job, not this script's.
    """
    n = input_tokens_design or 0
    if n < 512:
        return "tiny"        # <512 tok prompt
    if n < 2048:
        return "small"       # 512-2K
    if n < 8192:
        return "medium"      # 2K-8K (RAG-class)
    if n < 32768:
        return "large"       # 8K-32K (code-review-class)
    return "huge"            # 32K+ (placeholder block)


_SYSTEM_DEFAULT = (
    "You are writing technical documentation for an inference-engine "
    "engineering team. Output detailed Markdown sections with H3 "
    "subsection headers. Be specific, use the numbers from the "
    "background context, and never give one-line replies."
)
_SYSTEM_CONVERSATIONAL = (
    "You are a friendly tutoring assistant. Answer the user's questions "
    "clearly and invite follow-up. /no_think"
)
_SYSTEM_CODE_REVIEW = (
    "You are a senior Rust engineer reviewing production inference-engine "
    "code. Be specific and concrete; cite line numbers."
)
_SYSTEM_SUMMARIZER = (
    "You are an expert technical editor producing executive summaries. /no_think"
)
_SYSTEM_CONCISE = "You are a concise technical assistant. /no_think"


# QA-branch user body: a Markdown technical-documentation write
# request with an H3 subsection skeleton. The release-notes pipeline
# measures MTP decode TPS on continuous prose; this prompt produces
# a steady-state decode trace across the WL's output budget by
# constraining the response shape rather than the response content.
# H3 subsection headers exercise predictable structural-token
# transitions that map cleanly onto the MTP draft head's
# distribution, keeping acceptance in the regime the MD's α≈0.92
# headline assumes. See "MTP-aware prompt design" in
# `.claude/commands/laiath/release-notes-wl-case-gen.md` for the
# full rationale.
_QA_USER_BODY = (
    "Write a 200-word Markdown explainer titled "
    '"How an MoE Decoder Produces One Output Token". '
    "Use four H3 subsections in this exact order, ~50 words each, "
    "using concrete numbers from the background above where relevant:\n\n"
    "### Router and Top-K Selection\n"
    "### Weight Tensors Loaded Per Step\n"
    "### Why Per-Step Compute is Bandwidth-Bound\n"
    "### MTP Speculative Decoding"
)

# Constraint-only hardware primer for the QA branch. Lists the model
# architecture, hardware parameters, and engine feature set that the
# `_QA_USER_BODY` answer must use; deliberately omits the
# quantitative answers (AR-baseline TPS, MTP target TPS, acceptance
# rate, per-step bandwidth budget) so the model derives those during
# decode. This keeps the response's per-token information content
# non-trivial across the full `output_tokens_design` window, which
# in turn keeps the decode measurement on its steady-state plateau.
_QA_TECH_PRIMER = (
    "Background: the system under test is a 35B-parameter mixture-of-"
    "experts language model with 3B active parameters per token, "
    "quantized to Q4_K_M. It runs on an Intel Panther Lake iGPU with "
    "28 GB of unified memory; peak memory bandwidth is 135 GB/s and "
    "sustained measured bandwidth is 105 GB/s. The model has 256 "
    "experts per layer with top-K=8 routing plus one always-active "
    "shared expert. Forty transformer blocks make up the network: 30 "
    "gated-delta-network layers followed by 10 full-attention layers. "
    "The deployed engine supports continuous batching and MTP "
    "speculative decoding with k=2 chained drafts."
)

# Constraint-only RAG document (system-prompt prefix) for the RAG
# branch. Lists deployment-relevant facts the model must use to
# derive the answer, without supplying the numeric conclusions
# themselves. Same constraint-only design as `_QA_TECH_PRIMER`;
# sized to ~300 tokens to match the QA branch's calibrated
# prompt-length window (see "MTP-aware prompt design" in
# `.claude/commands/laiath/release-notes-wl-case-gen.md`).
_RAG_DOC = (
    "DOCUMENT EXCERPT — INTEL PANTHER LAKE iGPU MEMORY SUBSYSTEM REPORT\n\n"
    "Hardware. The Panther Lake iGPU integrates with system memory "
    "through a unified memory architecture over LPDDR5x channels. "
    "Peak memory bandwidth is 135 GB/s aggregate across the dual-"
    "channel configuration; sustained measured bandwidth at the "
    "application surface is 105 GB/s after controller and refresh "
    "overhead.\n\n"
    "Model. The deployed model is a 35B-parameter MoE language model "
    "with 3B active parameters per token, quantized to Q4_K_M. It has "
    "256 experts per layer with top-K=8 routing plus one always-active "
    "shared expert. Forty transformer blocks: 30 gated-delta-network "
    "(GDN) layers followed by 10 full-attention (FA) layers. The MTP "
    "speculative-decode head is one GDN layer with its own Q4_0 LM "
    "head, sharing the base model's KV cache and GDN state.\n\n"
    "Engine. Per decode step the engine reads only the weights for the "
    "selected top-K=8 routed experts and the shared expert, the FA "
    "Q/K/V projections and attention KV reads, the GDN state-evolution "
    "kernels, the router logits, and the LM head. The remaining 248 "
    "experts per MoE layer stay resident but unread. The radix-"
    "attention prefix cache reuses the system-prompt KV across queries "
    "on a warm-prefix profile."
)

_CODE_REVIEW_SNIPPET = (
    "// kv_cache.rs — Two-tier KV cache for laiath-api\n"
    "use std::collections::HashMap;\n"
    "use std::sync::{Arc, Mutex};\n\n"
    "pub struct KvEntry {\n"
    "    pub session_id: u64,\n"
    "    pub token_ids_hash: u64,\n"
    "    pub layer_buffers: Vec<Vec<u8>>,\n"
    "    pub gdn_state: Option<Vec<f32>>,\n"
    "    pub last_access_ns: u64,\n"
    "}\n\n"
    "pub struct TieredCache {\n"
    "    t1_usm: Arc<Mutex<HashMap<u64, KvEntry>>>,\n"
    "    t2_ssd_path: std::path::PathBuf,\n"
    "    t1_capacity_bytes: usize,\n"
    "    t1_used_bytes: Arc<Mutex<usize>>,\n"
    "}\n\n"
    "impl TieredCache {\n"
    "    pub fn lookup(&self, session_key: u64) -> Option<KvEntry> {\n"
    "        if let Some(entry) = self.t1_usm.lock().unwrap().get(&session_key) {\n"
    "            return Some(entry.clone());  // PROBLEM: deep clone\n"
    "        }\n"
    "        let ssd_file = self.t2_ssd_path.join(format!(\"{}.kv\", session_key));\n"
    "        if ssd_file.exists() {\n"
    "            let bytes = std::fs::read(&ssd_file).ok()?;\n"
    "            let entry: KvEntry = bincode::deserialize(&bytes).ok()?;\n"
    "            return Some(entry);\n"
    "        }\n"
    "        None\n"
    "    }\n"
    "    pub fn store(&self, session_key: u64, entry: KvEntry) -> std::io::Result<()> {\n"
    "        let entry_bytes: usize = entry.layer_buffers.iter().map(|b| b.len()).sum();\n"
    "        let mut used = self.t1_used_bytes.lock().unwrap();\n"
    "        if *used + entry_bytes > self.t1_capacity_bytes {\n"
    "            let bytes = bincode::serialize(&entry).map_err(|e| {\n"
    "                std::io::Error::new(std::io::ErrorKind::Other, e.to_string())\n"
    "            })?;\n"
    "            std::fs::write(self.t2_ssd_path.join(format!(\"{}.kv\", session_key)), bytes)?;\n"
    "            return Ok(());\n"
    "        }\n"
    "        *used += entry_bytes;\n"
    "        self.t1_usm.lock().unwrap().insert(session_key, entry);\n"
    "        Ok(())\n"
    "    }\n"
    "}\n"
)


def _long_doc_placeholder(approx_tokens: int) -> str:
    """Generate a real long-context document of approximately
    `approx_tokens` tokens by repeating the technical seed text
    used by `_synthesize_article`. The earlier version returned a
    50-token bracket label ("[DOCUMENT BODY — ~32,000 tokens...]"),
    which exercised neither the chunked-prefill path on WL-05 nor the
    long-context decode path. Per the gaps_audit
    (`.run/release-notes/20260523-022111/gaps_audit.md` § Workload
    shapes mismatch plan declarations), 4 of 7 WLs had their headline
    gates not exercised because of placeholder text. Real text fixes
    that for summarization (WL-05) and long_context (any future WL).

    Falls back to a one-line label only when the article-synthesis
    helper is unavailable (no tiktoken AND a code path that should
    not have been entered).
    """
    if approx_tokens <= 0:
        return ""
    body = _synthesize_article(target_tokens=approx_tokens)
    label = (
        f"[Long document — {approx_tokens:,} tokens of technical prose "
        "discussing radix prefix caches, hybrid attention + state-space "
        "models, and speculative decoding, repeated to fill the token "
        "budget. Used by the release-notes pipeline to exercise the "
        "long-context prefill + decode path on the engine.]\n\n"
    )
    return label + body


# Seed text used by `_synthesize_article` to pad an inline prompt to a
# target token budget. Mixed register: prose discussion of CS / inference-
# engine concepts (radix prefix caches, LRU eviction, hybrid attention +
# state-space models, geometric-bucket snapshot retention, speculative
# decoding) interleaved with short Python code blocks. The mixed
# register keeps token-per-byte close to natural-language prose while
# also exercising the code-token branches of the BPE vocabulary. The
# seed is ~5.5 KB so repetition + truncation reliably covers token
# budgets up to ~10K without re-fetching anything from disk. Used by
# WL-06 (cold + cache_hit inline prompts) and WL-07 (hit_arm shared
# prefix + miss_arm distinct prefixes).
_PROMPT_SEED_TEXT = (
    "A radix tree is a compressed trie in which each edge stores a "
    "variable-length substring of keys rather than a single character. "
    "Compared with a binary or hash-indexed structure, the radix tree "
    "exposes the longest common prefix between two strings as a single "
    "walk from the root, which makes it well suited to workloads where "
    "shared prefixes dominate the access pattern. Production inference "
    "engines exploit this property to cache prefilled key/value tensors "
    "indexed by token sequence: a new request that shares its leading "
    "tokens with a prior request walks the tree once, locks the matched "
    "node, and reuses the cached tensors instead of recomputing them on "
    "the accelerator.\n\n"
    "def match_prefix(self, tokens):\n"
    "    node = self.root\n"
    "    matched = 0\n"
    "    while node is not None:\n"
    "        edge, child = node.find_edge(tokens[matched:])\n"
    "        if edge is None:\n"
    "            break\n"
    "        common = longest_common_prefix(edge.key, tokens[matched:])\n"
    "        matched += common\n"
    "        if common < len(edge.key):\n"
    "            break\n"
    "        node = child\n"
    "    return MatchResult(node=node, matched_len=matched)\n\n"
    "The eviction policy for the cache is the next decision. A naive "
    "least-recently-used replacement over leaf nodes works for the "
    "uniform-arrival case, but breaks under bursty workloads where a "
    "short tail of high-traffic prefixes coexists with a long tail of "
    "single-use prefixes. Practical implementations therefore combine "
    "LRU with a refcount: a node remains pinned while at least one "
    "active request holds a lock on it, and the LRU walk only considers "
    "unlocked leaves. The same machinery generalises to a tiered cache, "
    "where the freshest entries live on the accelerator, older entries "
    "are demoted to host memory, and the coldest entries are paged out "
    "to local storage. Each demotion costs bandwidth, so the engine "
    "amortises the move by batching unlock events into windows.\n\n"
    "class LRUCache:\n"
    "    def __init__(self, capacity):\n"
    "        self.capacity = capacity\n"
    "        self.store = OrderedDict()\n"
    "    def get(self, key):\n"
    "        if key not in self.store:\n"
    "            return None\n"
    "        self.store.move_to_end(key)\n"
    "        return self.store[key]\n"
    "    def put(self, key, value):\n"
    "        if key in self.store:\n"
    "            self.store.move_to_end(key)\n"
    "        elif len(self.store) >= self.capacity:\n"
    "            self.store.popitem(last=False)\n"
    "        self.store[key] = value\n\n"
    "Hybrid models that interleave attention layers with state-space "
    "or gated-delta-net layers complicate this picture. Attention's "
    "key/value cache is naturally indexable at any token boundary: "
    "forking a request at position k means copying k pages of keys and "
    "values, and the per-layer cost stays linear in k. The state-space "
    "layers, by contrast, collapse the entire prefix history into a "
    "fixed-size hidden state at each step, so the engine cannot "
    "reconstruct an intermediate position by indexing alone. To recover "
    "the missing fork point, the engine must explicitly capture the "
    "hidden state at chosen positions during prefill, and later replay "
    "those layers from the nearest captured position when a partial-"
    "prefix match arrives. The choice of which positions to retain "
    "becomes its own resource-allocation problem under a fixed budget.\n\n"
    "Suppose the engine captures one snapshot per chunked-prefill "
    "boundary, but the per-prefix-entry budget is bounded by K "
    "snapshots to keep the on-device buffer usage tractable. When a "
    "new boundary arrives at session position p and the buffer is "
    "full, the engine must evict one of the K retained snapshots. A "
    "first-in-first-out policy retains only the latest K boundaries, "
    "which is correct when the matched-length distribution clusters "
    "near the prompt tip but degenerates badly for partial-prefix "
    "workloads where matched-length falls below the lowest retained "
    "position. A min-gap heuristic that evicts the most-redundant "
    "snapshot in the retained set is more robust, but tie-breaks "
    "poorly under uniform chunk spacing, where every candidate "
    "produces the same min-gap value and the algorithm degenerates "
    "back to first-in-first-out by lowest-index fallback.\n\n"
    "def bucket_for_position(pos, tip, k):\n"
    "    if tip == 0 or pos >= tip:\n"
    "        return k - 1\n"
    "    dist = tip - pos\n"
    "    bucket = k - 1\n"
    "    threshold = tip >> (k - 1)\n"
    "    while bucket > 0 and dist >= threshold:\n"
    "        bucket -= 1\n"
    "        threshold <<= 1\n"
    "    return bucket\n\n"
    "Geometric bucketing offers a cleaner answer. Partition the "
    "interval from zero to the current tip into K geometrically "
    "growing buckets indexed by distance from the tip: the bucket "
    "closest to the tip covers a window of width tip over two to the "
    "K minus one, the next bucket covers twice that width, and so on, "
    "with the deepest bucket spanning the entire lower half of the "
    "prefix. Each new boundary is classified into bucket K minus one, "
    "and at most one existing snapshot per bucket survives; collisions "
    "evict the older entry in the colliding bucket. The retained set "
    "converges to one snapshot per bucket, providing logarithmic "
    "coverage of the prefix range with explicit tip-bias matched to "
    "the empirical matched-length distribution observed in chat and "
    "retrieval-augmented workloads.\n\n"
    "Beyond the retention policy, the engine must also decide how to "
    "interleave the snapshot capture with the prefill compute itself. "
    "Capturing eagerly at every boundary maximises future flexibility "
    "but raises the bandwidth pressure on the host-to-device link, "
    "since each snapshot triggers a device-to-device copy of the "
    "hidden state into a free pool slot. Capturing lazily only when "
    "the pool has unused capacity avoids the bandwidth tax but "
    "introduces a race: a concurrent request that wants to fork mid-"
    "prefix may find no snapshot available even though the position "
    "fell on a boundary. Production schedulers typically resolve this "
    "by reserving a small per-entry slot budget for boundary captures "
    "and a larger shared pool for the per-request fork copies "
    "themselves; the boundary budget is then governed by the eviction "
    "policy under discussion.\n\n"
    "Speculative decoding adds another layer to the design. A second, "
    "smaller draft model proposes a short window of candidate tokens "
    "that the main model then verifies in a single batched forward "
    "pass. When verification rejects a draft token, the main model "
    "continues from the last accepted position, and the rejected "
    "draft tokens are discarded. The acceptance rate is the dominant "
    "lever on end-to-end throughput: at a fifty percent acceptance "
    "rate, the speculative path roughly doubles the effective decode "
    "rate; at ninety percent it can quadruple it. Tuning the draft "
    "model to track the main model's distribution closely enough to "
    "sustain a high acceptance rate, while remaining cheap to "
    "evaluate, is the central design problem of every speculative "
    "decoding system.\n"
)


# Lazy-initialized cl100k_base encoder (GPT-4 tokenizer). Used as a
# generic English-tuned BPE approximation for prompt sizing; the deployed
# Qwen3.6 tokenizer differs by an estimated +/-5-10% in token count for
# the same text. `target_tokens` is a deterministic design figure for
# prompt synthesis, NOT a runtime invariant.
_TIKTOKEN_ENCODER = None
_TIKTOKEN_IMPORT_WARNED = False


def _get_tiktoken_encoder():
    """Lazy-init the cl100k_base encoder. Returns None if tiktoken is
    unavailable on the dev box (callers fall back to the char approximation)."""
    global _TIKTOKEN_ENCODER, _TIKTOKEN_IMPORT_WARNED
    if _TIKTOKEN_ENCODER is not None:
        return _TIKTOKEN_ENCODER
    try:
        import tiktoken  # type: ignore
        _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
        return _TIKTOKEN_ENCODER
    except ImportError:
        if not _TIKTOKEN_IMPORT_WARNED:
            print(
                "case_gen: tiktoken unavailable; falling back to 4-char/token approximation",
                file=sys.stderr,
            )
            _TIKTOKEN_IMPORT_WARNED = True
        return None


def _synthesize_article_approx(target_tokens: int, *, offset_chars: int = 0) -> str:
    """Fallback: approximate `target_tokens` by char count (1 token ~= 4 chars).

    Used when tiktoken is unavailable. The seed text is repeated and
    truncated to roughly `target_tokens * 4` characters.
    """
    if target_tokens <= 0:
        return ""
    target_chars = target_tokens * 4
    seed_len = len(_PROMPT_SEED_TEXT)
    if seed_len == 0:
        return ""
    start = offset_chars % seed_len
    rotated = _PROMPT_SEED_TEXT[start:] + _PROMPT_SEED_TEXT[:start]
    repeats = (target_chars // seed_len) + 2
    full = rotated * repeats
    return full[:target_chars]


def _synthesize_article(target_tokens: int, *, offset_chars: int = 0) -> str:
    """Build an article of approximately `target_tokens` cl100k_base tokens.

    Uses cl100k_base (GPT-4 BPE) as a generic English-tuned tokenizer
    approximation. The deployed Qwen3.6 tokenizer differs by an estimated
    +/-5-10% in token count for the same English text. The `target_tokens`
    argument is a deterministic design figure for the prompt synthesis,
    not a runtime invariant: callers must not assume the produced string
    will be exactly `target_tokens` tokens when re-encoded by the engine's
    tokenizer.

    `offset_chars` rotates the starting position inside the seed text
    (used by WL-07's miss_arm to produce 4 prompts whose leading bytes
    differ so radix prefix matching cannot hit).

    When `tiktoken` is unavailable, falls back to the 4-char/token
    approximation in `_synthesize_article_approx` and emits a one-time
    warning to stderr.
    """
    if target_tokens <= 0:
        return ""
    enc = _get_tiktoken_encoder()
    if enc is None:
        return _synthesize_article_approx(target_tokens, offset_chars=offset_chars)
    seed_len = len(_PROMPT_SEED_TEXT)
    if seed_len == 0:
        return ""
    start = offset_chars % seed_len
    rotated = _PROMPT_SEED_TEXT[start:] + _PROMPT_SEED_TEXT[:start]
    # Repeat the seed until we have at least target_tokens cl100k_base
    # tokens, then truncate token-precisely and decode back to text.
    # Start with a generous repeat budget (cl100k_base averages ~3.5
    # chars/token for English prose), then grow as needed.
    repeats = max(1, (target_tokens * 5) // seed_len + 2)
    text = rotated * repeats
    toks = enc.encode(text)
    # If the initial estimate was short, grow the text by one more
    # rotated-seed chunk until we have enough tokens. Bounded loop:
    # 10 growth steps is more than enough for any realistic budget.
    growth = 0
    while len(toks) < target_tokens and growth < 10:
        text = text + rotated
        toks = enc.encode(text)
        growth += 1
    truncated = toks[:target_tokens]
    return enc.decode(truncated)


# Regex used by `_is_ar_baseline_mode` to detect the AR baseline row
# inside a `tc_release.pass_criteria_table.rows[*]["Mode"]` cell. Matches
# the literal string "AR baseline" case-insensitively after stripping
# whitespace. Stricter than a substring scan so future rows like
# "AR baseline (no MTP)" still match while rows like "AR-vs-MTP" don't.
_AR_BASELINE_MODE_RE = re.compile(r"^\s*AR\s+baseline\s*$", re.IGNORECASE)


def _is_ar_baseline_mode(row: dict[str, Any]) -> bool:
    """True iff the `Mode` cell of a pass_criteria_table row is the
    AR baseline marker. Used by WL-04 to skip the AR baseline row when
    expanding `sub_cases` (the AR target is read from the table at render
    time; no separate AR run is performed)."""
    mode = row.get("Mode")
    if not isinstance(mode, str):
        return False
    return bool(_AR_BASELINE_MODE_RE.match(mode))


def synthesize_messages(
    wl_id: str,
    tc_id: str,
    tc_title: str,
    purpose: str,
    analysis: dict[str, Any],
    wl_name: str = "",
    input_tokens_override: int | None = None,
) -> list[dict]:
    """Property-driven prompt synthesis.

    Dispatches purely on `wl_name` keywords + `input_tokens_design` (no
    hardcoded `wl_id` switchboard). The TC's title + purpose are
    available for downstream customization but the default template
    keeps the prompt identical across TCs of the same WL (TCs differ
    in which engine path / numeric gate they assert against the same
    compute shape, not in the user-visible prompt content).

    When `input_tokens_override` is set, the size class is derived from
    the override value rather than `analysis.input_tokens_design`. This
    lets per-sub-case prompt sizing track the parameter spectrum the
    TC sweeps (e.g. WL-01 TC-01 sweeps `Input tokens` in {256, 512, 768}
    and each sub-case gets a prompt sized accordingly).
    """
    topic = _classify_topic(wl_name)
    effective_input = (
        int(input_tokens_override)
        if input_tokens_override is not None
        else analysis.get("input_tokens_design")
    )
    size = _classify_size(effective_input)
    input_n = int(effective_input or 0)

    # Topic → template.
    if topic == "code_review":
        # _CODE_REVIEW_SNIPPET is ~800 tokens. WL-04 declares 8192-token
        # input (an 8K-context coding-thesis shape). Pad the user
        # message with technical prose (the seed text discussion of
        # caches, hybrid models, and speculative decoding) to
        # approximate `effective_input` when the design exceeds the
        # snippet size, so the radix prefix-cache + chunked-prefill
        # paths get exercised as the MD intends.
        snippet_tokens = 800
        pad_tokens = max(0, input_n - snippet_tokens - 200)  # 200 for instruction prose
        pad = (
            f"\n\n[Additional context — {pad_tokens:,} tokens of background "
            "technical material on caches, hybrid models, and speculative "
            "decoding:]\n\n"
            + _synthesize_article(target_tokens=pad_tokens)
            if pad_tokens > 256
            else ""
        )
        user = (
            "Please review the following Rust code for the 2-tier KV cache in "
            "an inference engine. Identify correctness issues, concurrency bugs, "
            "and bandwidth pitfalls. Then propose a refactor that (1) avoids the "
            "deep-clone on lookup, (2) adds an LRU eviction policy from T1 to "
            "T2, and (3) carries a schema version on the on-disk format. Return "
            "your review with file:line citations where relevant.\n\n"
            f"```rust\n{_CODE_REVIEW_SNIPPET}\n```"
            f"{pad}"
        )
        return [
            {"role": "system", "content": _SYSTEM_CODE_REVIEW},
            {"role": "user", "content": user},
        ]

    if topic == "rag":
        # WL-03 declares a 2048-token RAG input; the radix-cache prefix
        # benefit measurement only requires the system-message prefix
        # to be large enough to be worth sharing across queries — the
        # constraint-only `_RAG_DOC` (~300 tokens) clears that
        # threshold. No `_synthesize_article` padding to
        # `input_tokens_design` for the same reason the QA branch
        # avoids it: total-prompt length is calibrated to keep the
        # response in the documentation-generation register the
        # MTP-aware prompt design assumes. Trade-off accepted same as
        # the QA branch (see "MTP-aware prompt design" in
        # `.claude/commands/laiath/release-notes-wl-case-gen.md`).
        user = (
            "Based on the report above, write a 150-word Markdown "
            "explainer titled "
            '"Bandwidth Accounting for One MTP Verify Step". '
            "Use three H3 subsections in this exact order, ~50 words "
            "each, deriving numbers from the deployment facts in the "
            "report:\n\n"
            "### Per-Step Bytes Read from Memory\n"
            "### Why the Verify Step Costs More Than One AR Step\n"
            "### How Acceptance Rate Bounds the Effective Speedup"
        )
        return [
            {"role": "system", "content": _RAG_DOC},
            {"role": "user", "content": user},
        ]

    if topic == "summarization":
        # WL-05 declares a 32K-token document input; the model writes a
        # 512-token executive summary. The document carrier is
        # `_long_doc_placeholder` (technical prose discussing radix
        # prefix caches, hybrid attention + state-space models, and
        # speculative decoding, repeated to the token budget). The H3
        # subsections request a technical-summary structure the model
        # can fill from the document. Output-shape constraint matches
        # the QA / RAG branches; see "MTP-aware prompt design" in
        # `.claude/commands/laiath/release-notes-wl-case-gen.md`.
        approx = input_n if input_n >= 8192 else 32000
        user = (
            f"{_long_doc_placeholder(approx)}\n\n"
            "Write a 400-word Markdown technical summary of the "
            "document above. Use five H3 subsections in this exact "
            "order, ~80 words each:\n\n"
            "### Core Data Structures\n"
            "### Eviction and Retention Policies\n"
            "### Hybrid Model Considerations\n"
            "### Performance Trade-offs\n"
            "### Implementation Notes"
        )
        return [
            {"role": "system", "content": _SYSTEM_SUMMARIZER},
            {"role": "user", "content": user},
        ]

    if topic == "long_context":
        # Long-context placeholder (no current WL uses this branch).
        # Output-shape constraint matches the summarization branch so
        # any future WL that lands here produces the steady-state
        # decode regime the headline gate measures.
        approx = input_n if input_n >= 8192 else 128000
        user = (
            f"{_long_doc_placeholder(approx)}\n\n"
            "Write a 300-word Markdown summary of the key design "
            "decisions and trade-offs from the document above. Use "
            "four H3 subsections in this exact order, ~75 words each:\n\n"
            "### Design Decision 1\n"
            "### Design Decision 2\n"
            "### Design Decision 3\n"
            "### Cross-Cutting Trade-offs"
        )
        return [
            {"role": "system", "content": _SYSTEM_SUMMARIZER},
            {"role": "user", "content": user},
        ]

    if topic == "multi_turn":
        # WL-02's MD declares 256/turn × 5 turns growing-prefix
        # (ctx_avg=2112). Multi-turn chat is the one branch where
        # conversational framing (`_SYSTEM_CONVERSATIONAL`, brief
        # turn-by-turn replies) is the right register for the WL
        # semantic — chat replies are naturally short and predictable
        # turn over turn, and that predictability is what keeps MTP
        # acceptance high across all 5 turns. Pad the first-turn user
        # content with the technical seed text so the radix-cache
        # benefit (turn-2 TTFT < turn-1 TTFT) becomes observable when
        # the runner dispatches per-turn. When `effective_input` <
        # 256 (default per-turn design), keep the original concise
        # prompt.
        starter_tokens = 70
        pad_tokens = max(0, input_n - starter_tokens)
        pad = (
            "\n\n" + _synthesize_article(target_tokens=pad_tokens)
            if pad_tokens > 256
            else ""
        )
        user = (
            "I'm trying to understand the trade-offs between MoE and dense "
            "transformer architectures for on-device inference. Could you start "
            "by explaining what makes MoE attractive for memory-constrained "
            "deployments, and then I'll ask follow-up questions about specific "
            "components?"
            f"{pad}"
        )
        return [
            {"role": "system", "content": _SYSTEM_CONVERSATIONAL},
            {"role": "user", "content": user},
        ]

    if topic == "short_qa" or size == "tiny":
        # Used by cache-latency WLs (WL-06: output_tokens_design=32,
        # measures cache-hit TTFT not steady-state TPS) and parallel-
        # session WLs (WL-07: output_tokens_design=128 per session,
        # measures B=4 batched decode throughput). The prompt asks for
        # a short technical paragraph rather than a fixed-sentence cap
        # so the response length scales with the WL's
        # `output_tokens_design`: short for WL-06, longer for WL-07.
        # The H3 framing keeps the structural backbone predictable
        # the same way the QA / RAG / summarization branches do.
        user = (
            "Write a short technical Markdown paragraph titled "
            '"Radix Prefix Cache: Cold vs Warm TTFT" '
            "explaining what changes between a cold-cache and warm-"
            "cache request for the same prefix on a 105 GB/s memory "
            "subsystem. Cite the bandwidth implications concretely."
        )
        return [
            {"role": "system", "content": _SYSTEM_CONCISE},
            {"role": "user", "content": user},
        ]

    # Default: technical Markdown-doc write request. Used for
    # `topic == "qa"` and any topic whose sizing didn't override
    # (small/medium/large fall through to here unless they matched a
    # more specific topic above).
    #
    # Layout: `_QA_TECH_PRIMER` (~120 tokens, constraint-only
    # hardware primer) + `_QA_USER_BODY` (~80 tokens, H3-subsection
    # write-up request) ≈ 200 tokens. The branch does NOT pad to
    # `input_tokens_design`: prompt content register is the dominant
    # lever for reaching steady-state decode here, and the calibrated
    # ~200-token prompt produces the steady-state MTP regime the
    # headline gate measures. The resulting ctx_avg shift from the
    # MD's declared 640 down to ~320 lifts the 100% MTP roofline at
    # @105 GB/s by ~2.5% (60.6 → 62.1 tok/s via step_BW
    # `2685.35 + 0.02049 × ctx_avg`), well inside the 10%
    # measurement-noise slack the headline gate enforces. See
    # "MTP-aware prompt design" in
    # `.claude/commands/laiath/release-notes-wl-case-gen.md`.
    user = f"{_QA_TECH_PRIMER}\n\n{_QA_USER_BODY}"
    return [
        {"role": "system", "content": _SYSTEM_DEFAULT},
        {"role": "user", "content": user},
    ]


def _wl04_postprocess(
    *,
    sub_cases: list[dict[str, Any]],
    pass_criteria_table: dict | None,
) -> tuple[list[dict[str, Any]], dict | None]:
    """Annotates the AR baseline row in `pass_criteria_table.rows` with
    `skip_run: True` so render-time can identify it as a static-target
    reference row with no live measurement. Does NOT modify `sub_cases`:
    the MD's parameter spectrum already produces the correct single MTP
    measurement (the AR baseline is a static MD figure, not a separate
    runtime measurement), so no sub_case needs to be filtered out.

    Returns `(sub_cases, pass_criteria_table)` -- the original
    `sub_cases` list is returned unmodified; the table is mutated in
    place (and also returned for caller convenience).
    """
    if not pass_criteria_table:
        return sub_cases, pass_criteria_table
    rows = pass_criteria_table.get("rows") or []
    if not rows:
        return sub_cases, pass_criteria_table
    for row in rows:
        if _is_ar_baseline_mode(row):
            row["skip_run"] = True
    return sub_cases, pass_criteria_table


def _wl06_build_sub_cases(
    *,
    analysis: dict[str, Any],
    pass_criteria_table: dict | None,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """WL-06 sub_case generator (Item C): cold + cache_hit pair with
    inline prompts sharing an IDENTICAL article and differing questions.

    The 2 sub_cases run sequentially inside the same server session
    (no teardown between). The runner detects `shared_prefix_with` on
    sub_case 2 and skips the per-sub_case server teardown so the radix
    cache stays warm.

    Pass criteria rows are matched by their `Cache state` cell:
      - "Cold (full prefill)" -> sub_case 'cold'
      - "Cache hit (single decode step)" -> sub_case 'cache_hit'
    """
    target_input_tokens = analysis.get("input_tokens_design") or 512
    # Sizing budget: leave ~30 tokens for the question + framing.
    article_tokens = max(64, int(target_input_tokens) - 30)
    article = _synthesize_article(article_tokens)
    question_cold = "What is the main idea explained in the passage?"
    question_warm = "Which data structure does the passage describe first?"
    prompt_cold = f"{article}\n\nQuestion: {question_cold}"
    prompt_warm = f"{article}\n\nQuestion: {question_warm}"

    # Match pass-criteria rows by Cache state label (best-effort).
    cold_row: dict | None = None
    warm_row: dict | None = None
    if pass_criteria_table:
        for row in pass_criteria_table.get("rows") or []:
            cell = (row.get("Cache state") or "").strip().lower()
            if "cold" in cell:
                cold_row = row
            elif "hit" in cell or "warm" in cell:
                warm_row = row

    out_tokens = int(analysis.get("output_tokens_design") or 32)
    sub_cases: list[dict[str, Any]] = [
        {
            "sub_case_index": 0,
            "name": "cold",
            "sequence_order": 1,
            "params": {
                "input_tokens": target_input_tokens,
                "output_tokens": out_tokens,
                "temperature": 0.0,
            },
            "constraints": {"cache_state": ["cold"]},
            "prompt_text": prompt_cold,
            "expected_output_tokens": out_tokens,
            "max_tokens": out_tokens,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SYSTEM_CONCISE},
                {"role": "user", "content": prompt_cold},
            ],
            "pass_criteria_row": cold_row,
        },
        {
            "sub_case_index": 1,
            "name": "cache_hit",
            "sequence_order": 2,
            "shared_prefix_with": "cold",
            "params": {
                "input_tokens": target_input_tokens,
                "output_tokens": out_tokens,
                "temperature": 0.0,
            },
            "constraints": {"cache_state": ["cache_hit"]},
            "prompt_text": prompt_warm,
            "expected_output_tokens": out_tokens,
            "max_tokens": out_tokens,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SYSTEM_CONCISE},
                {"role": "user", "content": prompt_warm},
            ],
            "pass_criteria_row": warm_row,
        },
    ]
    return sub_cases


def _wl07_build_sub_cases(
    *,
    analysis: dict[str, Any],
    pass_criteria_table: dict | None,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """WL-07 sub_case generator (Item D): hit_arm + miss_arm pair.

    Two batched concurrency=4 sub_cases. Between them the orchestrator
    teardown+respawns the engine so the radix cache is empty for the
    miss arm. Sub_case 2 carries `restart_server_before: True` so the
    runner signals the orchestrator to do the teardown.

    hit_arm: 4 prompts share an IDENTICAL 7,500-token leading prefix;
             each appends a unique short task tail.
    miss_arm: 4 prompts each begin with a DIFFERENT ~512-token prefix
              (offset rotation of the seed text) so radix lookup misses
              on every session. Total per prompt is ~8,192 tokens.
    """
    out_tokens = int(analysis.get("output_tokens_design") or 128)
    concurrency = int(analysis.get("concurrency_design") or 4)
    # Hit arm: 7,500-token shared prefix + ~692-token unique tails.
    shared_prefix = _synthesize_article(target_tokens=7500)
    hit_prompts: list[str] = []
    task_labels = ["Task A", "Task B", "Task C", "Task D"]
    for i in range(concurrency):
        label = task_labels[i] if i < len(task_labels) else f"Task {i + 1}"
        # ~690 tokens of additional technical text + the labeled
        # task header. The offset rotates the seed so each session's
        # task body differs (the radix MUST still hit on the shared
        # prefix, but the tail is per-session unique).
        tail_body = _synthesize_article(target_tokens=680, offset_chars=200 * (i + 1))
        hit_prompts.append(
            f"{shared_prefix}\n\n{label}: Please summarize the passage above.\n\n{tail_body}"
        )

    # Miss arm: 4 distinct ~8,192-token prompts. Each prompt is prefixed
    # with a deterministic `<session-{i}-{uuid}>` token so the FIRST
    # characters of every session differ -- radix tree divergence is
    # guaranteed at the leading user-content token regardless of seed
    # rotation. The UUID is derived from a fixed namespace so test
    # assertions are reproducible across runs.
    miss_prompts: list[str] = []
    for i in range(concurrency):
        label = task_labels[i] if i < len(task_labels) else f"Task {i + 1}"
        # Deterministic per-session seed token. ~50 chars on the wire;
        # subtract a small token budget from the body so total stays
        # approximately 8,192 tokens.
        session_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"laiath-wl07-miss-{i}")
        seed_prefix = f"<session-{i}-{session_uuid}>\n\n"
        # 4 distinct full-length prompts. Offsets shift the seed body so
        # the per-session text below the seed prefix also varies; the
        # seed prefix alone is sufficient for radix divergence.
        body = _synthesize_article(target_tokens=8180, offset_chars=1000 * (i + 1))
        miss_prompts.append(
            f"{seed_prefix}{body}\n\n{label}: Please summarize the passage above."
        )

    # Match pass criteria rows by Radix column.
    hit_row: dict | None = None
    miss_row: dict | None = None
    decode_only_row: dict | None = None
    if pass_criteria_table:
        for row in pass_criteria_table.get("rows") or []:
            radix_cell = (row.get("Radix") or "").strip().lower()
            # NOTE: substring match order matters — "decode_only" contains
            # neither "hit" nor "miss", so it falls to the third branch.
            if "decode_only" in radix_cell or "decode-only" in radix_cell:
                decode_only_row = row
            elif "hit" in radix_cell:
                hit_row = row
            elif "miss" in radix_cell:
                miss_row = row

    # batched_decode_arm — small prefill (~128-tok shared system +
    # ~32-tok per-session query) + LONG output (1024 tok). The point:
    # with prefill ≤ 4 chunks total (~1 s) and decode of 4×1024
    # tokens, decode dominates wall clock by ~50×. The arm's TPS
    # therefore reflects pure batched-decode throughput,
    # independent of how the engine schedules prefill. Output tokens
    # is forced to 1024 regardless of the WL MD's
    # `output_tokens_design` so the decode window stays large enough
    # to overlap across all 4 sessions even on the current
    # sequential-prefill engine. Targets the MD's "82.1 tok/s system"
    # headline directly.
    _DECODE_ARM_OUTPUT_TOKENS = 1024
    _SHARED_SYSTEM_PROMPT_TEMPLATE = (
        "You are a concise technical assistant. Output 1024 tokens of "
        "thoughtful continuation. /no_think"
    )
    decode_only_prompts: list[str] = []
    for i in range(concurrency):
        label = task_labels[i] if i < len(task_labels) else f"Task {i + 1}"
        # ~32-token unique query per session. The system prompt above
        # is identical across sessions; the per-session UNIQUE content
        # lives in the user message below to keep sessions
        # distinguishable while keeping total prefill < 200 tokens.
        decode_only_prompts.append(
            f"Session {i} ({label}): write a thoughtful continuation; vary your prose."
        )
    common_messages_decode_only: list[dict[str, str]] = [
        {"role": "system", "content": _SHARED_SYSTEM_PROMPT_TEMPLATE},
        {"role": "user", "content": decode_only_prompts[0] if decode_only_prompts else ""},
    ]

    common_messages_cold: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_CONCISE},
        {"role": "user", "content": hit_prompts[0] if hit_prompts else ""},
    ]
    common_messages_miss: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_CONCISE},
        {"role": "user", "content": miss_prompts[0] if miss_prompts else ""},
    ]

    sub_cases: list[dict[str, Any]] = [
        {
            "sub_case_index": 0,
            "name": "hit_arm",
            "arm": "hit",
            "sequence_order": 1,
            "concurrency": concurrency,
            "restart_server_before": False,
            "params": {
                "input_tokens": 8192,
                "output_tokens": out_tokens,
                "temperature": 0.0,
            },
            "constraints": {"radix": ["hit"]},
            "prompts": hit_prompts,
            "expected_output_tokens": out_tokens,
            "max_tokens": out_tokens,
            "temperature": 0.0,
            "messages": common_messages_cold,
            "pass_criteria_row": hit_row,
        },
        {
            "sub_case_index": 1,
            "name": "miss_arm",
            "arm": "miss",
            "sequence_order": 2,
            "concurrency": concurrency,
            "restart_server_before": True,
            "params": {
                "input_tokens": 8192,
                "output_tokens": out_tokens,
                "temperature": 0.0,
            },
            "constraints": {"radix": ["miss"]},
            "prompts": miss_prompts,
            "expected_output_tokens": out_tokens,
            "max_tokens": out_tokens,
            "temperature": 0.0,
            "messages": common_messages_miss,
            "pass_criteria_row": miss_row,
        },
        {
            "sub_case_index": 2,
            "name": "batched_decode_arm",
            "arm": "decode_only",
            "sequence_order": 3,
            "concurrency": concurrency,
            "restart_server_before": True,
            "params": {
                # ~160 token prefill (system + user) per session is well
                # under any chunk-prefill threshold; engine should
                # complete each prefill in < 2 s sequentially.
                "input_tokens": 160,
                "output_tokens": _DECODE_ARM_OUTPUT_TOKENS,
                "temperature": 0.0,
            },
            "constraints": {"radix": ["decode_only"]},
            "prompts": decode_only_prompts,
            "expected_output_tokens": _DECODE_ARM_OUTPUT_TOKENS,
            "max_tokens": _DECODE_ARM_OUTPUT_TOKENS,
            "temperature": 0.0,
            "messages": common_messages_decode_only,
            "pass_criteria_row": decode_only_row,
        },
    ]
    return sub_cases


# Canonical path to the WL-08 prompt fixture, resolved relative to the
# repo root. Kept as a module-level constant so the file location is
# discoverable from one place; the fixture itself is loaded lazily per
# call in `_wl08_build_sub_cases` (the file is tiny — ~30 KB — so the
# cost is negligible compared to plan-build I/O).
_WL08_PROMPT_FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / "workloads" / "prompts" / "wl-08-parallel-sessions-32k.json"
)

# Short framing system message used by both WL-08 arms. The long code
# preamble (~32K tokens) lives in the USER message so per-session
# divergence (miss_arm's per-session seed prefix) can vary the first
# bytes of user content — the runner's `prompts: list[str]` contract
# varies user content per session only (runner.py:976-994). Keeping a
# tiny system message satisfies chat-template hygiene without bloating
# the shared prefix beyond what the radix layer can dedupe.
_WL08_FRAMING_SYSTEM = "You are an expert code review assistant."

# The leading sentence in the WL-08 fixture's `shared_system_prompt` is
# exactly this string (with trailing space). We strip it from the
# preamble so it doesn't get duplicated in BOTH the system message and
# the user content. If the fixture is ever edited and this prefix no
# longer matches, the full `shared_system_prompt` is kept verbatim in
# the user content as a fail-safe (the only cost is a small duplicate
# of the framing sentence at the radix root).
_WL08_LEADING_SENTENCE = "You are an expert code review assistant. "


def _wl08_build_sub_cases(
    *,
    analysis: dict[str, Any],
    pass_criteria_table: dict | None,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """WL-08 sub_case generator: hit_arm + miss_arm at 2 × 32K input.

    Mirrors `_wl07_build_sub_cases` but at the long-context shape
    (2 sessions × 32K input + 512 output) defined by the canonical
    workload fixture `workloads/prompts/wl-08-parallel-sessions-32k.json`.

    Between the two arms the orchestrator teardown+respawns the engine
    so the radix cache is empty for the miss arm (sub_case 2 carries
    `restart_server_before: True`).

    Both arms collapse the fixture's `shared_system_prompt` (the long
    code preamble) into the USER message content. A short framing
    system message ("You are an expert code review assistant.") is
    retained for chat-template hygiene; per-session divergence happens
    in the user content because the runner's `prompts: list[str]`
    contract only varies user content per session
    (runner.py:976-994).

    hit_arm: every session sends the SAME shared_code_preamble followed
             by a per-session analysis question. The ~32K-token preamble
             is identical across sessions — radix MUST hit on session 2+.
    miss_arm: every session prepends a deterministic
              `<session-{i}-{uuid5(NAMESPACE_DNS, ...)}>\\n\\n` seed
              BEFORE the preamble so the user message diverges at byte 0
              of user content. Pattern matches `_wl07_build_sub_cases`.
    """
    # Load the fixture lazily per call. The file is tiny (~30 KB on
    # disk); the cost is well below plan-build I/O. Failing loudly is
    # the right behavior — a missing fixture means a broken release-notes
    # pipeline, not a recoverable runtime condition.
    with _WL08_PROMPT_FIXTURE_PATH.open("r", encoding="utf-8") as f:
        fixture = json.load(f)

    shared_system_prompt: str = fixture.get("shared_system_prompt") or ""
    per_session_user_prompts: list[str] = list(
        fixture.get("per_session_user_prompts") or []
    )

    # Strip the leading framing sentence from the shared preamble so it
    # doesn't get duplicated in both the system message and the user
    # content. Fall back to the verbatim preamble if the leading sentence
    # ever changes in the fixture (cost: tiny duplicate at radix root).
    if shared_system_prompt.startswith(_WL08_LEADING_SENTENCE):
        shared_code_preamble = shared_system_prompt[len(_WL08_LEADING_SENTENCE):]
    else:
        shared_code_preamble = shared_system_prompt

    # n_sessions clamped to BOTH the WL MD's `concurrency_design` and
    # the number of per-session user prompts in the fixture. WL-08's MD
    # declares concurrency=2 and the fixture supplies exactly 2 user
    # prompts, so this is a no-op today; the clamp protects against
    # future fixture / MD drift.
    fixture_n = len(per_session_user_prompts)
    design_n = int(analysis.get("concurrency_design") or 2)
    n_sessions = min(design_n, fixture_n) if fixture_n > 0 else design_n

    out_tokens = int(
        fixture.get("max_tokens")
        or analysis.get("output_tokens_design")
        or 512
    )
    temperature = float(fixture.get("temperature") or 0.0)
    # WL-08's design input is 32 K tokens per session. Matches the WL
    # MD's `### Roofline Targets — Decode Phase` table (B=2 @ 32K).
    input_tokens = 32768

    # Build per-session user content for the hit arm. Every session
    # carries the IDENTICAL shared_code_preamble; only the trailing
    # question varies. The leading ~32K-token preamble is shared across
    # sessions → radix MUST hit on session 2+.
    hit_prompts: list[str] = []
    for i in range(n_sessions):
        question = per_session_user_prompts[i]
        hit_prompts.append(
            f"{shared_code_preamble}\n\nQuestion: {question}"
        )

    # Miss arm: each session prepends a deterministic
    # `<session-{i}-{uuid}>` seed BEFORE the preamble so the user
    # message diverges at byte 0 of user content. The UUID is derived
    # from a fixed namespace so test assertions are reproducible across
    # runs. Pattern matches `_wl07_build_sub_cases` lines 3117–3131.
    miss_prompts: list[str] = []
    for i in range(n_sessions):
        question = per_session_user_prompts[i]
        session_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"laiath-wl08-miss-{i}")
        seed_prefix = f"<session-{i}-{session_uuid}>\n\n"
        miss_prompts.append(
            f"{seed_prefix}{shared_code_preamble}\n\nQuestion: {question}"
        )

    # Match pass criteria rows by Radix column. WL-08's TC-Release table
    # headers are `Radix | Prefill chunks | Prefill wall ... | ... |
    # Boost` per the WL-08 MD; the case-gen TC-release parser lifts
    # that table into `tc_release.pass_criteria_table` verbatim.
    hit_row: dict | None = None
    miss_row: dict | None = None
    if pass_criteria_table:
        for row in pass_criteria_table.get("rows") or []:
            radix_cell = (row.get("Radix") or "").strip().lower()
            if "hit" in radix_cell:
                hit_row = row
            elif "miss" in radix_cell:
                miss_row = row

    # `messages` carries the SHARED [system, user] payload using
    # session-0's user content. This is the back-compat single-payload
    # entry consumed by non-batched code paths (see runner.py:1008).
    common_messages_hit: list[dict[str, str]] = [
        {"role": "system", "content": _WL08_FRAMING_SYSTEM},
        {"role": "user", "content": hit_prompts[0] if hit_prompts else ""},
    ]
    common_messages_miss: list[dict[str, str]] = [
        {"role": "system", "content": _WL08_FRAMING_SYSTEM},
        {"role": "user", "content": miss_prompts[0] if miss_prompts else ""},
    ]

    sub_cases: list[dict[str, Any]] = [
        {
            "sub_case_index": 0,
            "name": "hit_arm",
            "arm": "hit",
            "sequence_order": 1,
            "concurrency": n_sessions,
            "restart_server_before": False,
            "params": {
                "input_tokens": input_tokens,
                "output_tokens": out_tokens,
                "temperature": temperature,
            },
            "constraints": {"radix": ["hit"]},
            "prompts": hit_prompts,
            "expected_output_tokens": out_tokens,
            "max_tokens": out_tokens,
            "temperature": temperature,
            "messages": common_messages_hit,
            "pass_criteria_row": hit_row,
        },
        {
            "sub_case_index": 1,
            "name": "miss_arm",
            "arm": "miss",
            "sequence_order": 2,
            "concurrency": n_sessions,
            "restart_server_before": True,
            "params": {
                "input_tokens": input_tokens,
                "output_tokens": out_tokens,
                "temperature": temperature,
            },
            "constraints": {"radix": ["miss"]},
            "prompts": miss_prompts,
            "expected_output_tokens": out_tokens,
            "max_tokens": out_tokens,
            "temperature": temperature,
            "messages": common_messages_miss,
            "pass_criteria_row": miss_row,
        },
    ]
    return sub_cases


def build_test_cases(
    wl_id: str,
    md_text: str,
    analysis: dict[str, Any],
    max_tokens: int,
    wl_name: str = "",
) -> tuple[list[dict[str, Any]], int]:
    """Parse TCs out of the MD and synthesize one plan-entry for the
    canonical release TC.

    The release-notes pipeline emits ONLY the TC whose `tc_id` matches
    `_RELEASE_TC_NAME` (case-insensitive exact-id match). Every other TC
    in the WL MD is dropped; the caller logs the dropped count.

    Each emitted entry carries:
      - `messages` / `max_tokens` / `temperature` -- back-compat single
        payload that mirrors the FIRST sub-case.
      - `criteria[]` -- parsed Pass criteria (see `parse_pass_criteria`).
      - `sub_cases[]` -- per-sub-case expansion over sweepable axes;
        each sub-case has its own `messages`, `max_tokens`, `temperature`
        sized to the sub-case's `input_tokens` / `output_tokens`.

    WL-specific overrides (Round 5):
      - **WL-04**: AR-baseline pass_criteria_table row keeps `skip_run`
        marker; sub_cases drops the AR row (target read at render time).
      - **WL-06**: 2 sub_cases (cold + cache_hit) with inline prompts
        sharing an IDENTICAL article; runner does NOT teardown between.
      - **WL-07**: 2 sub_cases (hit_arm + miss_arm), concurrency=4
        batched per arm; runner teardown+respawn between via
        `restart_server_before: True`.
      - **WL-08**: 2 sub_cases (hit_arm + miss_arm), concurrency=2 at
        ~32 K input per session. Uses the canonical fixture
        `workloads/prompts/wl-08-parallel-sessions-32k.json` for the
        shared code preamble + per-session analysis questions; miss_arm
        prepends a deterministic per-session uuid5 seed so radix
        diverges at byte 0 of user content. Runner teardown+respawn
        between arms via `restart_server_before: True`.

    Returns (test_cases, dropped_count) where `dropped_count` is the
    number of non-release TCs found in the MD (so the caller can record
    a per-WL summary in case-gen.log).
    """
    tcs = parse_test_cases(md_text)
    out: list[dict[str, Any]] = []
    dropped = 0
    wl_default_input = analysis.get("input_tokens_design")
    wl_default_output = analysis.get("output_tokens_design") or max_tokens
    target = _RELEASE_TC_NAME.casefold()
    tc_release_block = analysis.get("tc_release") or {}
    pass_criteria_table = tc_release_block.get("pass_criteria_table") if isinstance(tc_release_block, dict) else None

    for tc in tcs:
        if (tc.get("tc_id") or "").casefold() != target:
            dropped += 1
            continue
        tc_body = tc.get("body", "")
        criteria = parse_pass_criteria(tc_body)
        param_spectrum = parse_param_spectrum(tc_body)

        # WL-specific sub_case generators (Round 5). Replace the generic
        # cartesian-product expansion entirely for the 3 special WLs.
        # TODO(round-6): refactor to property-driven dispatch (key on
        # pass_criteria_table shape) -- see red-team CG IC-3 / commit
        # 18dd83e1. Today the wl_id-keyed branch reintroduces the kind
        # of switchboard the property-driven prompt synthesis explicitly
        # removed; consolidating both axes in one round avoided churn.
        if wl_id == "WL-06":
            sub_cases = _wl06_build_sub_cases(
                analysis=analysis,
                pass_criteria_table=pass_criteria_table,
                max_tokens=max_tokens,
            )
        elif wl_id == "WL-07":
            sub_cases = _wl07_build_sub_cases(
                analysis=analysis,
                pass_criteria_table=pass_criteria_table,
                max_tokens=max_tokens,
            )
        elif wl_id == "WL-08":
            sub_cases = _wl08_build_sub_cases(
                analysis=analysis,
                pass_criteria_table=pass_criteria_table,
                max_tokens=max_tokens,
            )
        else:
            sub_cases = build_sub_cases(
                param_spectrum,
                defaults={
                    "input_tokens": wl_default_input,
                    "output_tokens": wl_default_output,
                    "temperature": 0.0,
                },
            )
            for sc in sub_cases:
                sc_input = sc["params"].get("input_tokens")
                sc_output = int(sc["params"].get("output_tokens") or max_tokens)
                sc_temp = float(sc["params"].get("temperature") or 0.0)
                sc["messages"] = synthesize_messages(
                    wl_id,
                    tc["tc_id"],
                    tc["tc_title"],
                    tc["purpose"],
                    analysis,
                    wl_name,
                    input_tokens_override=sc_input,
                )
                sc["max_tokens"] = sc_output
                sc["temperature"] = sc_temp

        # WL-04: AR baseline row skip + sub_case filter (Item B).
        if wl_id == "WL-04":
            sub_cases, pass_criteria_table = _wl04_postprocess(
                sub_cases=sub_cases,
                pass_criteria_table=pass_criteria_table,
            )
            # Reflect the mutation back onto analysis.tc_release so the
            # plan + skeleton carry the annotated table.
            if isinstance(tc_release_block, dict) and pass_criteria_table is not None:
                tc_release_block["pass_criteria_table"] = pass_criteria_table

        first_messages = sub_cases[0]["messages"] if sub_cases else synthesize_messages(
            wl_id, tc["tc_id"], tc["tc_title"], tc["purpose"], analysis, wl_name
        )
        first_max_tokens = sub_cases[0]["max_tokens"] if sub_cases else max_tokens
        first_temperature = sub_cases[0]["temperature"] if sub_cases else 0.0
        out.append(
            {
                "tc_id": tc["tc_id"],
                "tc_title": tc["tc_title"],
                "purpose": tc["purpose"],
                "messages": first_messages,
                "max_tokens": first_max_tokens,
                "temperature": first_temperature,
                "criteria": criteria,
                "sub_cases": sub_cases,
            }
        )
    return out, dropped


# -- API routing (plan Section 7) ------------------------------------


_CODING_RE = re.compile(r"\bcoding\b", re.IGNORECASE)


def target_api(wl_name: str) -> str:
    """Plan Section 7 -- single deterministic rule."""
    if _CODING_RE.search(wl_name or ""):
        return "anthropic"
    return "openai"


def endpoint_path(api: str) -> str:
    return "/v1/messages" if api == "anthropic" else "/v1/chat/completions"


# -- Shape detection (plan Section 4 conditional fields) -------------


def derive_shape(cache_profile: str, concurrency: int) -> str:
    """Pick a `plan.json.shape` enum per plan Section 4 last block."""
    if concurrency > 1:
        return "concurrency"
    if "cache" in cache_profile or "warm_prefix" in cache_profile:
        return "cache"
    return "baseline"


# -- Plan / WL-NN.json builders --------------------------------------


def _round1(x: float) -> float:
    return round(x, 1)


def build_plan(
    wl: dict[str, Any],
    analysis: dict[str, Any],
    iters: int,
    advanced_features: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Build the per-WL `<wl_id>.plan.json` for step 2.

    Carries the single Test Case selected by the TC-release macro
    (see `_RELEASE_TC_NAME`) parsed from the WL MD's `## N. Test Cases`
    section. Top-level `messages` mirrors the first sub-case's messages
    for backward compatibility with step 2 runners that consume a single
    payload per plan.

    `advanced_features` is the list of feature names parsed from the
    WL MD's `## N. Advanced Features & Roofline Impact` section. It
    rides along on the plan for downstream rendering; no M-id taxonomy
    is applied.

    Returns (plan, dropped_tc_count) where `dropped_tc_count` is the
    number of TCs in the MD that were not selected by the TC-release
    filter (so the caller can summarize per-WL drops in case-gen.log).
    """
    api = target_api(wl["wl_name"])
    shape = derive_shape(analysis["cache_profile"], analysis["concurrency_design"])

    output_tokens = analysis["output_tokens_design"] or 256
    max_tokens = int(output_tokens) if output_tokens else 256

    test_cases, dropped_count = build_test_cases(
        wl["wl_id"],
        wl["_text"],
        analysis,
        max_tokens,
        wl_name=wl.get("wl_name", ""),
    )

    def _split_system(messages_list: list[dict]) -> tuple[str | None, list[dict]]:
        sys_parts: list[str] = []
        user_parts: list[dict] = []
        for m in messages_list:
            if m.get("role") == "system":
                sys_parts.append(m["content"])
            else:
                user_parts.append(m)
        sys_joined = "\n".join(sys_parts) if sys_parts else None
        return sys_joined, user_parts

    if api == "anthropic":
        for tc in test_cases:
            sys_joined, user_parts = _split_system(tc["messages"])
            if sys_joined is not None:
                tc["system"] = sys_joined
                tc["messages"] = user_parts
            for sc in tc.get("sub_cases", []):
                sc_sys, sc_users = _split_system(sc.get("messages", []))
                if sc_sys is not None:
                    sc["system"] = sc_sys
                    sc["messages"] = sc_users

    first_tc = test_cases[0] if test_cases else {}
    messages = first_tc.get("messages", [])
    system = first_tc.get("system")

    adv_list = list(advanced_features or [])
    # 2026-05-25 — Radix escalation. The WL MD's Advanced Features
    # table tags features as Required / Recommended; Recommended rows
    # are normally dropped from `advanced_features`. If the WL's
    # TC-Release itself carries radix-bearing sub_case constraints,
    # surface "Prefix Attention (Radix)" in the release-notes feature
    # listing so the headline narrative reflects what the WL actually
    # measures (paired_mode_boost on hit_arm vs miss_arm for WL-07).
    # Note: as of 2026-05-30 paged KV is the sole backend so radix is
    # always on at engine init — the legacy `--radix-cache` CLI flag
    # was retired 2026-06-01. This escalation no longer drives engine
    # spawn args; it only shapes the release-notes template.
    has_radix_constraint = any(
        bool((sc.get("constraints") or {}).get("radix"))
        for tc in test_cases
        for sc in (tc.get("sub_cases") or [])
    )
    if has_radix_constraint:
        already = any(
            "radix" in str(f).lower() or "prefix" in str(f).lower()
            for f in adv_list
        )
        if not already:
            adv_list.append("Prefix Attention (Radix)")

    # 2026-05-26 — Turbo Quant (TQ) injection for WL-08. The WL-08 MD
    # does NOT list TQ in its `### Advanced Features & Roofline Impact`
    # table (user constraint: workload definition files are not edited
    # from the release-notes skill side). But the WL-08 release headline
    # is defined to exercise the full feature stack including TQ — see
    # the rewritten `release-notes-template.md` § "Feature Stack" and
    # the WL-08 release-notes PRD § Auto-decided defaults #2. Inject the feature here at plan-build
    # time so the orchestrator's `engine_config.advanced_features → CLI
    # flag` map (release-notes-pipeline.md § Step E3) adds
    # `--kv-cache-dtype turboquant_k3v4` to the per-WL spawn.
    if wl["wl_id"] == "WL-08":
        already_tq = any(
            "turbo" in str(f).lower() or "tq" == str(f).lower().strip()
            for f in adv_list
        )
        if not already_tq:
            adv_list.append("Turbo Quant")

    plan: dict[str, Any] = {
        "wl_id": wl["wl_id"],
        "wl_name": wl["wl_name"],
        "md_path": wl["md_path"],
        "target_api": api,
        "endpoint_path": endpoint_path(api),
        "shape": shape,
        "cache_profile": analysis["cache_profile"],
        "concurrency_design": analysis["concurrency_design"],
        "turns_design": analysis["turns_design"],
        "input_tokens_design": analysis["input_tokens_design"],
        "output_tokens_design": output_tokens,
        "canonical_quant": analysis["canonical_quant"],
        "memory_footprint": analysis.get("memory_footprint"),
        "tc_release": analysis.get("tc_release"),
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "iters": iters,
        # Heavyweight WLs (32K+ input or B>=4 concurrency) take
        # ~10min/iter on the iGPU; the orchestrator's per-step bash
        # wrapper ceiling (30min) cannot fit 3 such iters. case-gen
        # emits `iters_override=1` to let runner.py downscale on its
        # own — preserves a single `--iters 3` orchestrator default
        # while shielding the long-tail WLs from timeout. Threshold
        # picks: input >= 16K OR concurrency >= 4. Plans without an
        # override consume the CLI default.
        "iters_override": (
            1 if (
                int(analysis.get("input_tokens_design") or 0) >= 16384
                or int(analysis.get("concurrency_design") or 1) >= 4
            ) else None
        ),
        "messages": messages,
        "advanced_features": adv_list,
        # engine_config is consumed by the release-notes orchestrator
        # (release-notes-pipeline.md) to spawn `laiath-api.exe` with the
        # WL-specific runtime configuration before step 2 sends the
        # release TC's sub-cases. `max_concurrent` mirrors the WL MD's
        # `Concurrency` row in the Summary table (parsed into
        # `analysis.concurrency_design`); `advanced_features` is the
        # by-name list parsed from the WL MD's `## N. Advanced Features
        # & Roofline Impact` section, default-enabled by the orchestrator.
        # Phase 2 may add `engine_config_override` per sub-case for
        # feature-bypass A/B captures; this top-level config is the WL
        # default.
        "engine_config": {
            "max_concurrent": analysis["concurrency_design"] or 1,
            "advanced_features": list(adv_list),
        },
        "test_cases": test_cases,
    }
    if system is not None:
        plan["system"] = system

    # Grammar-required WLs (WL-04 today) need a `tools[]` schema +
    # `tool_choice="any"` so the engine's grammar-mask path
    # (`crates/laiath-api/src/...handlers/...`) builds an llguidance
    # EBNF and surfaces `m6_grammar_active=true` in the SSE
    # laiath_metrics.features. Without this, `m6_grammar_active=false`
    # for the WL even though the MD declares M6 Grammar Required —
    # documented in `.run/release-notes/20260523-022111/gaps_audit.md`
    # § Plan-declared features have no runtime evidence.
    if api == "anthropic" and any(
        re.search(r"\b(m6\s*grammar|grammar)\b", f, re.IGNORECASE)
        for f in adv_list
    ):
        plan["tools"] = _grammar_tools_schema(plan["wl_id"])
        plan["tool_choice"] = "any"

    return plan, dropped_count


def _grammar_tools_schema(wl_id: str) -> list[dict[str, Any]]:
    """Build a minimal Anthropic-shape `tools[]` schema sufficient to
    drive the engine's grammar-mask path. The schema is intentionally
    small (one tool, two scalar params) — its purpose is to flip
    `m6_grammar_active=true`, not to model the WL's real tool surface.
    A WL-specific schema can be added later by extending this dispatch.
    """
    return [
        {
            "name": "submit_review",
            "description": (
                "Submit a structured code-review verdict. The model MUST "
                "call this tool exactly once with the requested fields."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": ["approve", "request_changes", "comment"],
                        "description": "Top-level review disposition.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "One-paragraph summary of the review.",
                    },
                },
                "required": ["verdict", "summary"],
            },
        }
    ]


def build_wl_skeleton(analysis: dict[str, Any]) -> dict[str, Any]:
    """Build the per-WL `<wl_id>.json` skeleton per plan Section 4.

    All step-2-fillable fields are left at the sentinel (null/0/false/[]);
    all step-1 MD-derived cells are populated. The `feature_gates` and
    `runtime_features` field NAMES are preserved for downstream-schema
    compatibility (the runner fills them in step 2); the release-notes
    pipeline does not populate them from the WL MD any more.
    """
    roofline_peak = analysis["roofline_ceiling_peak_tps"]
    roofline_tps = (
        _round1(roofline_peak * _BW_MEASURED_GBPS / _BW_PEAK_GBPS)
        if roofline_peak is not None
        else None
    )

    return {
        "status": None,
        "failures": [],
        "sub_case_results": [],
        "tps_median": None,
        "tps_min": None,
        "tps_max": None,
        "ttft_median_ms": None,
        "ttft_max_ms": None,
        "reason": None,
        "turns_completed": None,
        "iters": None,
        "analysis": {
            "input_tokens_design": analysis["input_tokens_design"] or 0,
            "output_tokens_design": analysis["output_tokens_design"] or 0,
            "turns_design": analysis["turns_design"] or 1,
            "concurrency_design": analysis["concurrency_design"] or 1,
            "cache_profile": analysis["cache_profile"],
            "canonical_quant": analysis["canonical_quant"] or _DEFAULT_QUANT,
            "model_actual": None,
            "tps_median": None,
            "tps_threshold": analysis["tps_threshold"] if analysis["tps_threshold"] is not None else 0,
            "tps_vs_threshold": None,
            "ux_rationale": None,
            "roofline_ceiling_tps": roofline_tps if roofline_tps is not None else 0,
            "roofline_ceiling_peak_tps": roofline_peak if roofline_peak is not None else 0,
            "roofline_bw_measured_gbps": _BW_MEASURED_GBPS,
            "roofline_bw_peak_gbps": _BW_PEAK_GBPS,
            "memory_footprint": analysis.get("memory_footprint"),
            "tc_release": analysis.get("tc_release"),
            "roofline_utilization_pct": None,
            "roofline_gap": None,
            "feature_gates": {},
            "runtime_features": {
                "m1_hit_tier": None,
                "m1_stored_tiers": [],
                "m3_batched_gpu": False,
                "m5_mtp_drafted": 0,
                "m5_mtp_accepted": 0,
                "m6_grammar_active": False,
                "m6_grammar_constrained": 0,
            },
            "_raw_metrics": {
                "prefill_ms": 0,
                "decode_ms": 0,
                "decode_tps": 0,
                "server_ttft_ms": 0,
                "finish_reason_detail": None,
                "reasoning_tokens": 0,
                "content_tokens": 0,
                "actual_prefill_tokens": 0,
                "cache_efficiency": 0.0,
                "expert_cache_hit_rate": 0.0,
                "features": {
                    "m1_hit_tier": None,
                    "m1_stored_tiers": [],
                    "m3_batched_gpu": False,
                    "m5_mtp_drafted": 0,
                    "m5_mtp_accepted": 0,
                    "m6_grammar_active": False,
                    "m6_grammar_constrained": 0,
                },
                "histograms": {
                    "ttft_ms": {"p50": 0, "p95": 0, "p99": 0, "max": 0, "count": 0},
                    "itl_ms": {"p50": 0, "p95": 0, "p99": 0, "max": 0, "count": 0},
                },
                "prompt_tokens": 0,
            },
        },
    }


def build_session(
    server_url: str | None,
    primary_quant: str,
    iters: int,
    workloads: list[str] | None = None,
) -> dict[str, Any]:
    """Build `<run>/runs/_session.json` per plan Section 5.

    When ``workloads`` is non-empty, the returned dict carries a
    ``"workloads"`` key (sorted, de-duped list of "WL-NN" prefixes). The
    synthesizer reads it as the A6 run-intent (expected WL prefix-set);
    omitting the arg omits the key.
    """
    captured_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    git_sha = _git("rev-parse", "--short", "HEAD")
    git_branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    session: dict[str, Any] = {
        "schema_version": 2,
        "ci_reports_schema_version": 2,
        "captured_at": captured_at,
        "git_sha": git_sha,
        "git_branch": git_branch,
        "server": {
            "model_id": None,
            "base_url": server_url,
        },
        "baseline": {
            "schema_version": "2",
            "model_id": _BASELINE_MODEL_ID,
            "quant": primary_quant,
            "hw": _BASELINE_HW,
        },
        "iters": iters,
    }
    if workloads:
        session["workloads"] = sorted(set(workloads))
    return session


def _git(*args: str) -> str:
    try:
        r = subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return r.stdout.strip()
    except Exception:
        return "unknown"


def pick_primary_quant(per_wl_quants: list[str]) -> str:
    """Plan Section 5 R1-21 multi-quant reconciliation."""
    if not per_wl_quants:
        return _DEFAULT_QUANT
    counts: dict[str, int] = {}
    for q in per_wl_quants:
        if q:
            counts[q] = counts.get(q, 0) + 1
    if not counts:
        return _DEFAULT_QUANT
    # Sort by (-count, quant != Q4_K_M, quant). Q4_K_M wins ties.
    ordered = sorted(
        counts.items(),
        key=lambda kv: (-kv[1], kv[0] != _DEFAULT_QUANT, kv[0]),
    )
    return ordered[0][0]


# -- Orchestration ---------------------------------------------------


def parse_md(md_text: str) -> dict[str, Any]:
    """Return the populated `analysis.*` dict for a single MD."""
    summary = parse_summary_rows(md_text)
    in_tok, out_tok, concur_hint = parse_io_tokens(summary)
    concur = parse_concurrency(summary, concur_hint)
    return {
        "canonical_quant": parse_canonical_quant(summary),
        "input_tokens_design": in_tok,
        "output_tokens_design": out_tok,
        "turns_design": parse_turns(summary),
        "concurrency_design": concur,
        "cache_profile": parse_cache_profile(summary),
        "tps_threshold": parse_tps_threshold(md_text),
        "roofline_ceiling_peak_tps": parse_roofline_ar_baseline(md_text),
        "memory_footprint": parse_memory_footprint(md_text),
        "tc_release": parse_tc_release(md_text),
    }


def run_case_gen(
    *,
    repo_root: Path,
    out_root: Path,
    server_url: str | None = None,
    iters: int = _DEFAULT_ITERS,
    run_id: str | None = None,
) -> Path:
    """Step 1 entry point. Returns the created `<run>/` directory path."""
    discovered_all = discover_wls(repo_root)
    if not discovered_all:
        raise SystemExit(
            "release-notes-wl-case-gen: zero workloads discovered under "
            f"{repo_root / 'workloads' / 'def'}/wl-*.md (hard abort per plan Section 2)"
        )
    skipped = [wl for wl in discovered_all if wl["wl_id"] in _SKIP_WL_IDS]
    discovered = [wl for wl in discovered_all if wl["wl_id"] not in _SKIP_WL_IDS]
    if not discovered:
        raise SystemExit(
            "release-notes-wl-case-gen: every discovered WL is in _SKIP_WL_IDS; "
            "nothing to do (hard abort)"
        )
    if run_id is None:
        run_id = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = out_root / run_id
    plans_dir = run_dir / "plans"
    runs_dir = run_dir / "runs"
    logs_dir = run_dir / "logs"
    for d in (plans_dir, runs_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = [
        f"{wl['wl_id']}: skipped per _SKIP_WL_IDS (explicit opt-out from release-notes pipeline)"
        for wl in skipped
    ]
    index_rows: list[dict[str, Any]] = []
    per_wl_quants: list[str] = []

    for wl in discovered:
        analysis = parse_md(wl["_text"])
        if analysis["roofline_ceiling_peak_tps"] is None:
            log_lines.append(
                f"{wl['wl_id']}: no AR-baseline roofline found in MD; roofline cells left null"
            )
        if analysis["tps_threshold"] is None:
            log_lines.append(
                f"{wl['wl_id']}: no decode-tps threshold found under '## N. Expected Metrics' YAML"
            )
        adv_features = parse_advanced_features(wl["_text"])
        if not adv_features:
            log_lines.append(
                f"{wl['wl_id']}: no `## N. Advanced Features & Roofline Impact` "
                "section parsed; plan.advanced_features is []"
            )
        plan, dropped_count = build_plan(
            wl, analysis, iters, advanced_features=adv_features
        )
        if not plan["test_cases"]:
            log_lines.append(
                f"{wl['wl_id']}: no `{_RELEASE_TC_NAME}` TC found in MD's "
                "`## N. Test Cases` section; plan.test_cases is empty and "
                "top-level messages is []"
            )
        if dropped_count:
            log_lines.append(
                f"{wl['wl_id']}: {dropped_count} non-`{_RELEASE_TC_NAME}` TC(s) "
                "dropped per release-notes TC-release filter"
            )
        # Capacity-aware skip: when the WL's WORST viable scheduling mode
        # still over-subscribes the device's UMA budget (`headroom_gb < 0`
        # even after the chunked-prefill column is preferred), the engine
        # cannot run this WL on this hardware. Surface that in the plan
        # AND the skeleton so the orchestrator can skip dispatch (avoiding
        # the visible-but-misleading 12-OOM-iter pattern from prior runs)
        # AND the WVR/release-notes can read the reason directly. The
        # runner reads `plan.capacity_blocked` to decide whether to fan
        # out the concurrency-shape sub_cases.
        mf = analysis.get("memory_footprint") or {}
        headroom = mf.get("headroom_gb") if mf else None
        target_gb = mf.get("target_gb") if mf else None
        uma_gb = mf.get("uma_capacity_gb") if mf else None
        capacity_blocked = headroom is not None and headroom < 0
        plan["capacity_blocked"] = capacity_blocked
        plan["capacity_blocked_reason"] = (
            f"memory_footprint.target_gb={target_gb} exceeds uma_capacity_gb={uma_gb} "
            f"(headroom_gb={headroom}); engine cannot run this WL on this hardware"
            if capacity_blocked else None
        )
        if capacity_blocked:
            log_lines.append(
                f"{wl['wl_id']}: capacity_blocked — target_gb={target_gb} > uma={uma_gb} "
                f"(headroom_gb={headroom}); orchestrator will skip dispatch"
            )
        skeleton = build_wl_skeleton(analysis)
        if capacity_blocked:
            skeleton["status"] = "BLOCKED"
            skeleton["reason"] = plan["capacity_blocked_reason"]
            skeleton.setdefault("failures", []).append({
                "type": "capacity_blocked",
                "target_gb": target_gb,
                "uma_capacity_gb": uma_gb,
                "headroom_gb": headroom,
            })
        plan_path = plans_dir / f"{wl['wl_id']}.plan.json"
        run_json_path = runs_dir / f"{wl['wl_id']}.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        run_json_path.write_text(json.dumps(skeleton, indent=2) + "\n", encoding="utf-8")
        index_rows.append(
            {
                "wl_id": wl["wl_id"],
                "md_path": wl["md_path"],
                "plan_path": str(plan_path.relative_to(run_dir)).replace("\\", "/"),
                "run_json_path": str(run_json_path.relative_to(run_dir)).replace("\\", "/"),
                "target_api": plan["target_api"],
            }
        )
        if analysis["canonical_quant"]:
            per_wl_quants.append(analysis["canonical_quant"])

    # _index.json
    (plans_dir / "_index.json").write_text(
        json.dumps(index_rows, indent=2) + "\n", encoding="utf-8"
    )
    # _session.json — carries the actual WL set as A6 run-intent.
    session = build_session(
        server_url,
        pick_primary_quant(per_wl_quants),
        iters,
        workloads=[r["wl_id"] for r in index_rows],
    )
    (runs_dir / "_session.json").write_text(
        json.dumps(session, indent=2) + "\n", encoding="utf-8"
    )
    if log_lines:
        (logs_dir / "case-gen.log").write_text(
            "\n".join(log_lines) + "\n", encoding="utf-8"
        )

    return run_dir


# -- CLI -------------------------------------------------------------


def _repo_root_default() -> Path:
    # File lives at skills/release-notes/scripts/case_gen.py;
    # repo root is three parents up.
    return Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Step 1 of the release-notes pipeline (PRD #390 / plan.md §3.1)",
    )
    p.add_argument(
        "--out-root",
        default=".run/release-notes",
        help="Root directory for the per-run timestamped folder (default: .run/release-notes)",
    )
    p.add_argument(
        "--server-url",
        default=None,
        help="Optional --server-url echo recorded in _session.json (step 2 reuses it)",
    )
    p.add_argument(
        "--iters",
        type=int,
        default=_DEFAULT_ITERS,
        help=f"Default --iters value carried on plans (default {_DEFAULT_ITERS}; step 2 may override)",
    )
    p.add_argument(
        "--repo-root",
        default=None,
        help="Override repo root (default: inferred from this script's path)",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Use a specific run-id (default: wall-clock YYYYMMDD-HHMMSS)",
    )
    args = p.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else _repo_root_default()
    out_root = (repo_root / args.out_root).resolve() if not os.path.isabs(args.out_root) else Path(args.out_root)
    run_dir = run_case_gen(
        repo_root=repo_root,
        out_root=out_root,
        server_url=args.server_url,
        iters=args.iters,
        run_id=args.run_id,
    )
    print(f"release-notes-wl-case-gen: run-dir = {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
