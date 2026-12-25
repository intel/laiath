# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for skills/release-notes/scripts/case_gen.py.

Covers:
  - TC-release filter: only the TC whose `tc_id` matches
    `_RELEASE_TC_NAME` (case-insensitive) is emitted; all other TCs are
    dropped silently.
  - `parse_advanced_features`: parses the WL MD's
    `## N. Advanced Features & Roofline Impact` section into a list of
    verbatim feature-name strings.
  - Sub-case full expansion: no cap is applied; every cartesian-product
    combination of sweepable axes inside the TC-release Test Case
    survives.
  - Criterion classifier taxonomy (memory_peak vs speedup precedence,
    reference rows, e2e latency, etc.) -- unchanged by the TC-release
    refactor.
"""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "skills" / "release-notes" / "scripts"))

import case_gen  # noqa: E402




class ClassifierMemoryPeakBeforeSpeedupTests(unittest.TestCase):
    """B2: memory_peak rule runs before speedup."""

    def test_peak_memory_with_act_times_2_classified_as_memory_peak(self):
        # The systemic mis-classification example. The text contains `×` (U+00D7)
        # in "act×2" which used to trigger Rule 1 (speedup).
        text = "Peak memory @batch=4 (chunked target, act×2) | <= 24.36 GB"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "memory_peak")
        self.assertEqual(c["unit"], "GB")
        self.assertEqual(c["threshold"], 24.36)

    def test_genuine_speedup_still_classified_as_speedup(self):
        text = "MTP speedup vs AR baseline >= 1.5×"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "speedup")
        self.assertEqual(c["unit"], "ratio")

    def test_memory_after_eviction_with_act_times_2_classified_as_memory_peak(self):
        # WL-05 TC-13 edge case: "Memory after eviction (chunked target act×2) | <= 23.04 GB".
        # No "peak" keyword, but "memory" + "GB" should be enough signal.
        text = "Memory after eviction (chunked target act×2) | <= 23.04 GB"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "memory_peak")
        self.assertEqual(c["unit"], "GB")
        self.assertEqual(c["threshold"], 23.04)

    def test_roofline_floor_in_gb_classified_as_memory_peak(self):
        # WL-01 TC-04 edge case: "Roofline floor (1× everything): 22.72 GB Q4_K_M ...".
        # Has "1×" (would trigger speedup) but the criterion is a memory floor.
        text = "Roofline floor (1× everything): 22.72 GB Q4_K_M / 26.19 GB Q5_K_M"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "memory_peak")
        self.assertEqual(c["unit"], "GB")


class AxisLabelInputLengthAliasTests(unittest.TestCase):
    """B3: `Input Length` and `Output Length` map to canonical axis names."""

    def test_input_length_alias(self):
        self.assertEqual(case_gen._AXIS_LABEL_MAP.get("Input Length"), "input_tokens")
        self.assertEqual(case_gen._AXIS_LABEL_MAP.get("Input length"), "input_tokens")

    def test_output_length_alias(self):
        self.assertEqual(case_gen._AXIS_LABEL_MAP.get("Output Length"), "output_tokens")
        self.assertEqual(case_gen._AXIS_LABEL_MAP.get("Output length"), "output_tokens")




class PassCriteriaTrailingBulletsTests(unittest.TestCase):
    """B6: table-form Pass criteria block also captures trailing bullets."""

    def test_table_then_bullets_both_captured(self):
        body = """**Pass criteria**:

| Turn | Chunked target | Hard Ceiling |
|---|---|---|
| 1 | 22.99 GB | 28 GB |
| 3 | 23.02 GB | 28 GB |

- MTP overhead <= 500 MB
- No OOM across any turn
- Headroom >= 4.96 GB
"""
        criteria = case_gen.parse_pass_criteria(body)
        kinds = [c["raw_text"] for c in criteria]
        # Two table data rows + three bullets.
        self.assertEqual(len(criteria), 5)
        self.assertTrue(any("MTP overhead" in k for k in kinds))
        self.assertTrue(any("No OOM" in k for k in kinds))
        self.assertTrue(any("Headroom" in k for k in kinds))


class ThresholdExtractionBracketTests(unittest.TestCase):
    """Gap C-a: bracket-range form `[lo, hi]` resolves to a bound, not
    the first incidental number in the text."""

    def test_ttft_bracket_range_picks_upper_bound(self):
        # "All turns 1-4 TTFT range | [140, 260] ms" -- ttft_gate is an
        # upper-bound criterion; threshold = 260, NOT 1.0 (which the old
        # first-float scan would pick from "turns 1-4").
        text = "All turns 1-4 TTFT range | [140, 260] ms"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "ttft_gate")
        self.assertEqual(c["threshold"], 260.0)

    def test_non_ttft_bracket_range_picks_lower_bound(self):
        # Acceptance rate range "[15, 50] %" -- non-upper-bound kind
        # takes the LOWER bound (15).
        text = "Acceptance rate range | [15, 50] %"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "acceptance_rate")
        self.assertEqual(c["threshold"], 15.0)


class ThresholdExtractionLastOpPreferenceTests(unittest.TestCase):
    """Gap C-b: when multiple op-adjacent numbers appear, the LAST one
    (typically the post-pipe metric value) wins -- not the first one,
    which often belongs to a parenthetical qualifier."""

    def test_parenthetical_qualifier_does_not_shadow_real_threshold(self):
        # "Hit rate (cache cap >= 4) | >= 95%" -- the first op (`>= 4`)
        # is a parenthetical qualifier on cache capacity; the threshold
        # we care about is the SECOND op (`>= 95`).
        text = "Hit rate (cache cap >= 4) | >= 95%"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["threshold"], 95.0)


class MemoryDeltaClassifierTests(unittest.TestCase):
    """Memory delta criteria classify as memory_delta (MB-anchored)."""

    def test_memory_delta_classified(self):
        text = "Memory delta T1->T5 | <= 60 MB"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "memory_delta")
        self.assertEqual(c["unit"], "MB")
        self.assertEqual(c["threshold"], 60.0)
        self.assertEqual(c["op"], "le")

    def test_kv_growth_classified(self):
        text = "KV growth T1->T5 | <= 42 MB"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "memory_delta")
        self.assertEqual(c["unit"], "MB")
        self.assertEqual(c["threshold"], 42.0)


class RadixCacheHitRateClassifierTests(unittest.TestCase):
    """Radix cache hit rate criteria classify as radix_cache_hit_rate."""

    def test_cache_hit_rate_classified(self):
        text = "Cache hit rate = 75%"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "radix_cache_hit_rate")
        self.assertEqual(c["unit"], "%")

    def test_hit_rate_with_qualifier_classified(self):
        text = "Hit rate (cache cap >= 4) | >= 95%"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "radix_cache_hit_rate")
        self.assertEqual(c["unit"], "%")
        self.assertEqual(c["threshold"], 95.0)


class E2ELatencyBudgetClassifierTests(unittest.TestCase):
    """E2E latency budget classifies under its own kind, not ttft_gate."""

    def test_e2e_seconds_classified(self):
        text = "E2E total <= 26.70s"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "e2e_latency_budget")
        self.assertEqual(c["unit"], "s")
        self.assertEqual(c["threshold"], 26.7)

    def test_end_to_end_ms_classified(self):
        text = "End-to-end latency <= 5000 ms"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "e2e_latency_budget")
        self.assertEqual(c["unit"], "ms")
        self.assertEqual(c["threshold"], 5000.0)


class OutputTokenCountClassifierTests(unittest.TestCase):
    def test_output_length_classified(self):
        text = "Output length >= 400 tokens"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "output_token_count")
        self.assertEqual(c["unit"], "tokens")
        self.assertEqual(c["threshold"], 400.0)


class ReferenceTableRowClassifierTests(unittest.TestCase):
    """`<label> | <number><unit>?` with no operator is reference data."""

    def test_cold_8k_reference(self):
        text = "Cold 8K | 0.86s"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "reference_table_row")

    def test_bare_number_reference(self):
        text = "4,096 | 22.5"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "reference_table_row")

    def test_concurrency_reference(self):
        text = "1 | 8.0"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "reference_table_row")

    def test_ttft_gate_not_misclassified_as_reference(self):
        # RHS starts with `<=`, not a digit -- reference rule rejects.
        text = "TTFT | <= 250 ms"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "ttft_gate")


class ExpertUnionSizeClassifierTests(unittest.TestCase):
    def test_expert_union_classified(self):
        text = "Expert union at verify | <= 25 experts"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "expert_union_size")
        self.assertEqual(c["unit"], "experts")


class FeatureMarkerPresentClassifierTests(unittest.TestCase):
    def test_marker_classified(self):
        text = "prefix_cache_hit_rate marker | matches expected"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "feature_marker_present")


class PercentDiffClassifierTests(unittest.TestCase):
    def test_paired_pct_difference_classified(self):
        text = "Cached vs uncached TTFT (T1-T4) | <= 10% difference"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "percent_diff")
        self.assertEqual(c["unit"], "%")

    def test_variance_stays_stability(self):
        text = "TPS variance < 5%"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "stability")


class RSquaredLinearityClassifierTests(unittest.TestCase):
    def test_r_squared_classified(self):
        # Uses ASCII "(R^2)" -- production MD uses Unicode but both should match.
        text = "E2E linearity (R^2) > 0.99"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "r_squared_linearity")

    def test_unicode_r_squared_classified(self):
        text = "E2E linearity (R²) > 0.99"
        c = case_gen._classify_criterion(text)
        self.assertEqual(c["kind"], "r_squared_linearity")


_MINIMAL_ANALYSIS = {
    "canonical_quant": "Q4_K_M",
    "input_tokens_design": 512,
    "output_tokens_design": 256,
    "turns_design": 1,
    "concurrency_design": 1,
    "cache_profile": "cold_start",
    "tps_threshold": None,
    "roofline_ceiling_peak_tps": None,
}


class TcReleaseMacroTests(unittest.TestCase):
    """`_RELEASE_TC_NAME` is the centralized macro for the release TC id."""

    def test_macro_default_value(self):
        self.assertEqual(case_gen._RELEASE_TC_NAME, "TC-release")


class TcReleaseFilterTests(unittest.TestCase):
    """`build_test_cases` emits ONLY the TC whose `tc_id` matches
    `_RELEASE_TC_NAME` (case-insensitive); other TCs are dropped."""

    _MD_TEMPLATE = """## 10. Test Cases

### TC-01: Baseline Decode TPS

**Purpose**: Throughput floor at 32K context.

**Pass criteria**:
- All runs >= 32.6 tok/s

### {release_id}: Release-gate Run

**Purpose**: Single canonical release validation.

**Pass criteria**:
- All runs >= 25.0 tok/s

### TC-99: Negative OOM Path

**Purpose**: Configuration that should OOM.
"""

    def test_only_release_tc_emitted(self):
        md = self._MD_TEMPLATE.format(release_id="TC-release")
        tcs, dropped = case_gen.build_test_cases(
            "WL-XX", md, _MINIMAL_ANALYSIS, max_tokens=256
        )
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["tc_id"], "TC-release")
        self.assertEqual(dropped, 2)

    def test_match_is_case_insensitive(self):
        # WL MDs may carry mixed-case TC ids; the filter is case-insensitive.
        md = self._MD_TEMPLATE.format(release_id="TC-Release")
        tcs, dropped = case_gen.build_test_cases(
            "WL-XX", md, _MINIMAL_ANALYSIS, max_tokens=256
        )
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["tc_id"], "TC-Release")
        self.assertEqual(dropped, 2)

    def test_no_release_tc_returns_empty(self):
        md = """## 10. Test Cases

### TC-01: Some TC

**Purpose**: Unrelated.
"""
        tcs, dropped = case_gen.build_test_cases(
            "WL-XX", md, _MINIMAL_ANALYSIS, max_tokens=256
        )
        self.assertEqual(tcs, [])
        self.assertEqual(dropped, 1)

    def test_unrelated_tc_id_substring_does_not_match(self):
        # `TC-release-future` is NOT `TC-release` (exact-id match).
        md = """## 10. Test Cases

### TC-release-future: Future Release Candidate

**Purpose**: Some future TC.
"""
        tcs, dropped = case_gen.build_test_cases(
            "WL-XX", md, _MINIMAL_ANALYSIS, max_tokens=256
        )
        self.assertEqual(tcs, [])
        self.assertEqual(dropped, 1)


class AdvancedFeaturesParserTests(unittest.TestCase):
    """`parse_advanced_features` extracts feature names verbatim from
    the WL MD's `Advanced Features & Roofline Impact` section."""

    def test_h2_table_with_bold_labels(self):
        md = """## 8. Advanced Features & Roofline Impact

| Feature | Roofline impact |
|---|---|
| **Two-tier KV Cache (HiCache)** | Lowers cold TTFT |
| **MTP Speculative Decoding (k=2)** | Lifts decode TPS 1.5x |
| Radix prefix cache | Amortizes prefix |
"""
        feats = case_gen.parse_advanced_features(md)
        self.assertEqual(
            feats,
            [
                "Two-tier KV Cache",
                "MTP Speculative Decoding",
                "Radix prefix cache",
            ],
        )

    def test_h3_and_spelling(self):
        # H3 + "and" spelling of "&".
        md = """### Advanced Features and Roofline Impact

- Continuous Batching: amortizes weight BW across batch
- Grammar (llguidance): structured output
"""
        feats = case_gen.parse_advanced_features(md)
        self.assertEqual(feats, ["Continuous Batching", "Grammar"])

    def test_section_absent_returns_empty(self):
        md = """## 1. Some other section

Nothing here.
"""
        self.assertEqual(case_gen.parse_advanced_features(md), [])

    def test_dedup_preserves_first_seen_order(self):
        md = """## 8. Advanced Features & Roofline Impact

- MTP Speculative Decoding
- Radix prefix cache
- mtp speculative decoding
"""
        feats = case_gen.parse_advanced_features(md)
        self.assertEqual(
            feats, ["MTP Speculative Decoding", "Radix prefix cache"]
        )

    def test_skips_known_header_label(self):
        # First-cell label "Feature" / "Capability" / "Name" / "Item" is
        # treated as a markdown table header row, not a data row, even
        # when the separator row is missing.
        md = """## 8. Advanced Features & Roofline Impact

| Feature | Notes |
| HiCache | Lowers cold TTFT |
"""
        feats = case_gen.parse_advanced_features(md)
        self.assertEqual(feats, ["HiCache"])


class SubCaseFullExpansionTests(unittest.TestCase):
    """`build_sub_cases` performs full cartesian-product expansion; the
    legacy 2-corner cap has been removed."""

    def test_three_input_values_yield_three_sub_cases(self):
        spectrum = {"input_tokens": [256, 512, 1024]}
        sub_cases = case_gen.build_sub_cases(
            spectrum, defaults={"input_tokens": 512, "output_tokens": 128}
        )
        self.assertEqual(len(sub_cases), 3)
        self.assertEqual(
            [sc["params"]["input_tokens"] for sc in sub_cases],
            [256, 512, 1024],
        )

    def test_two_axis_cartesian_expansion(self):
        spectrum = {
            "input_tokens": [256, 512],
            "output_tokens": [64, 128],
        }
        sub_cases = case_gen.build_sub_cases(
            spectrum, defaults={"input_tokens": 512, "output_tokens": 128}
        )
        self.assertEqual(len(sub_cases), 4)

    def test_no_sweep_axis_yields_one_sub_case(self):
        spectrum = {"cache_state": ["cold"]}
        sub_cases = case_gen.build_sub_cases(
            spectrum, defaults={"input_tokens": 512, "output_tokens": 128}
        )
        self.assertEqual(len(sub_cases), 1)
        self.assertEqual(sub_cases[0]["constraints"], {"cache_state": ["cold"]})


class MemoryFootprintParserTests(unittest.TestCase):
    """`parse_memory_footprint` extracts TOTAL / TARGET / HEADROOM /
    UMA capacity from the `### Memory Footprint` H3 subsection."""

    def test_single_column_form(self):
        md = """## Summary

### Memory Footprint

| Component | "GB" (= GiB) |
|-----------|-------------:|
| Model weights | 21.059 |
| OS overhead | 1.000 |
| **TOTAL (act x 1)** | **22.241** |
| **TARGET (act x 2)** | **22.334** |
| **Headroom (target vs 28 GB)** | **5.67** |
"""
        mf = case_gen.parse_memory_footprint(md)
        self.assertEqual(mf["total_gb"], 22.241)
        self.assertEqual(mf["target_gb"], 22.334)
        self.assertEqual(mf["headroom_gb"], 5.67)
        self.assertEqual(mf["uma_capacity_gb"], 28.0)

    def test_multi_column_worst_case(self):
        # WL-03 style: chunked vs full -- take worst case (max TARGET,
        # min HEADROOM).
        md = """## Summary

### Memory Footprint

| Component | chunked (T=512) | full (T=2048) |
|-----------|----------------:|--------------:|
| Model weights | 21.059 | 21.059 |
| **TOTAL (act x 1)** | **22.791** | **23.069** |
| **TARGET (act x 2)** | **22.885** | **23.440** |
| **Headroom (target vs 28 GB)** | **5.12** | **4.56** |
"""
        mf = case_gen.parse_memory_footprint(md)
        self.assertEqual(mf["target_gb"], 23.440)   # max TARGET
        self.assertEqual(mf["total_gb"], 23.069)    # max TOTAL
        self.assertEqual(mf["headroom_gb"], 4.56)   # min HEADROOM
        self.assertEqual(mf["uma_capacity_gb"], 28.0)

    def test_section_absent_returns_none(self):
        md = "## Summary\n\nNothing memory-related here.\n"
        self.assertIsNone(case_gen.parse_memory_footprint(md))

    def test_worst_case_column_is_consistent(self):
        # WL-05 "full" column overflows the UMA. The worst-case column
        # (max TARGET) is `full`, so total/target/headroom must all
        # come from that column. Headroom cell is "N/A (over by 8.50)"
        # -> reported as -8.50 to keep an unambiguous overcommit signal.
        md = """## Summary

### Memory Footprint

| Component | chunked (T=512) | full (T=32K) |
|-----------|----------------:|-------------:|
| Model weights | 21.059 | 21.059 |
| **TOTAL (act x 1)** | **24.748** | **30.578** |
| **TARGET (act x 2)** | **24.842** | **36.501** |
| **Headroom (target vs 28 GB)** | **3.16** | **N/A (over by 8.50)** |
"""
        mf = case_gen.parse_memory_footprint(md)
        self.assertEqual(mf["target_gb"], 36.501)
        self.assertEqual(mf["total_gb"], 30.578)
        self.assertEqual(mf["headroom_gb"], -8.50)
        self.assertEqual(mf["uma_capacity_gb"], 28.0)


class BuildPlanReleaseFilterTests(unittest.TestCase):
    """`build_plan` returns `(plan, dropped_count)` and the plan carries
    `advanced_features[]` (Mxx fields are gone)."""

    def test_plan_has_advanced_features_and_dropped_count(self):
        md = """---
wl_id: WL-99
wl_name: WL-99 (test fixture)
---

## Summary

| Property | Value |
|---|---|
| Model | Qwen3.6-35B-A3B |
| Quantization | Q4_K_M |
| Input / Output | 512 / 256 tokens |
| Turns | 1 |
| Concurrency | single |
| Cache State | cold start |

## 8. Advanced Features & Roofline Impact

- HiCache
- MTP Speculative Decoding

## 10. Test Cases

### TC-release: Release-gate Run

**Purpose**: Release validation.

**Pass criteria**:
- All runs >= 25.0 tok/s

### TC-01: Other TC

**Purpose**: Unrelated.
"""
        wl = {
            "wl_id": "WL-99",
            "wl_name": "WL-99 (test fixture)",
            "md_path": "workloads/def/wl-99.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        plan, dropped = case_gen.build_plan(
            wl, analysis, iters=3, advanced_features=["HiCache", "MTP Speculative Decoding"]
        )
        self.assertEqual(plan["advanced_features"], ["HiCache", "MTP Speculative Decoding"])
        self.assertEqual(dropped, 1)
        self.assertEqual(len(plan["test_cases"]), 1)
        self.assertEqual(plan["test_cases"][0]["tc_id"], "TC-release")
        # Legacy Mxx fields are gone from the plan schema.
        for legacy in ("required_features", "deferred_test_cases", "skipped_test_cases"):
            self.assertNotIn(legacy, plan)
        # engine_config is the contract the orchestrator consumes to
        # spawn the engine before this WL's runner invocation.
        self.assertIn("engine_config", plan)
        self.assertEqual(
            plan["engine_config"],
            {
                "max_concurrent": 1,  # WL doc "Concurrency: single" -> 1
                "advanced_features": ["HiCache", "MTP Speculative Decoding"],
            },
        )

    def test_engine_config_max_concurrent_from_concurrency_design(self):
        # Concurrency=batch-4 -> max_concurrent=4 on engine_config.
        md = """---
wl_id: WL-98
wl_name: WL-98 (concurrency fixture)
---

## Summary

| Property | Value |
|---|---|
| Quantization | Q4_K_M |
| Input / Output | 512 / 256 tokens |
| Turns | 1 |
| Concurrency | batch-4 |
| Cache State | cold start |

## 10. Test Cases

### TC-release: Release Run

**Purpose**: Release validation.
"""
        wl = {
            "wl_id": "WL-98",
            "wl_name": "WL-98 (concurrency fixture)",
            "md_path": "workloads/def/wl-98.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        plan, _ = case_gen.build_plan(wl, analysis, iters=3, advanced_features=[])
        self.assertEqual(plan["engine_config"]["max_concurrent"], 4)
        self.assertEqual(plan["engine_config"]["advanced_features"], [])


class TcReleasePurposeParserTests(unittest.TestCase):
    """`parse_tc_release_purpose` reads the `**Purpose**:` paragraph
    inside the `### TC-Release: ...` block."""

    def test_single_line_purpose(self):
        md = """## 9. Test Cases

### TC-Release: Headline

**Purpose**: Validate release-headline throughput at the nominal shape.

**Target**: 80% × @105 GB/s.
"""
        self.assertEqual(
            case_gen.parse_tc_release_purpose(md),
            "Validate release-headline throughput at the nominal shape.",
        )

    def test_purpose_spans_multiple_lines(self):
        md = """## 9. Test Cases

### TC-Release: Headline

**Purpose**: First sentence of the purpose paragraph.
Second sentence that continues on the next line without a blank
break, including a third line.

**Target**: foo
"""
        self.assertEqual(
            case_gen.parse_tc_release_purpose(md),
            "First sentence of the purpose paragraph. "
            "Second sentence that continues on the next line without a blank "
            "break, including a third line.",
        )

    def test_no_tc_release_block_returns_none(self):
        md = """## 9. Test Cases

### TC-01: Other TC

**Purpose**: This should not be picked up because it's outside TC-Release.
"""
        self.assertIsNone(case_gen.parse_tc_release_purpose(md))

    def test_tc_release_present_but_no_purpose_line(self):
        md = """## 9. Test Cases

### TC-Release: Headline

**Target**: 80% × @105 GB/s.
"""
        self.assertIsNone(case_gen.parse_tc_release_purpose(md))


class TcReleaseReportedMetricParserTests(unittest.TestCase):
    """`parse_tc_release_reported_metric` returns a list of strings:
    1-element for the singular paragraph form, N-element for the
    plural bullet-list form."""

    def test_singular_paragraph_returns_one_element_list(self):
        md = """### TC-Release: Headline

**Purpose**: foo.

**Reported metric**: MTP decode TPS at 80% × @105 measured = **48.5 tok/s** (single-session, cold cache, ctx_avg=640). 100% roofline reference = 60.6 tok/s @105.
"""
        rm = case_gen.parse_tc_release_reported_metric(md)
        self.assertIsNotNone(rm)
        self.assertEqual(len(rm), 1)
        self.assertIn("48.5 tok/s", rm[0])
        self.assertIn("60.6 tok/s @105", rm[0])

    def test_plural_bullet_list_returns_two_element_list_wl07(self):
        # Exact WL-07 fragment (wl-07-parallel-sessions.md lines 637-639).
        md = """### TC-Release: Radix Hit/Miss Total Throughput (Release Headline)

**Purpose**: anything.

**Reported metrics**:
- **Total throughput boost (radix hit / miss)** = **1.92×** at this 4×8192 / 7,500-shared / 128-output workload (33,280 tokens served).
- **Decode-time TPS (B=4 batched MTP, isolated decode steady state)** = **82.1 tok/s** system / **20.5 tok/s** per-session.

---
"""
        rm = case_gen.parse_tc_release_reported_metric(md)
        self.assertIsNotNone(rm)
        self.assertEqual(len(rm), 2)
        self.assertIn("Total throughput boost", rm[0])
        self.assertIn("1.92", rm[0])
        self.assertIn("Decode-time TPS", rm[1])
        self.assertIn("82.1 tok/s", rm[1])

    def test_neither_form_returns_none(self):
        md = """### TC-Release: Headline

**Purpose**: foo.

**Target**: 80% × @105.
"""
        self.assertIsNone(case_gen.parse_tc_release_reported_metric(md))

    def test_no_tc_release_block_returns_none(self):
        md = """### TC-01: Not the release TC

**Reported metric**: this should be invisible.
"""
        self.assertIsNone(case_gen.parse_tc_release_reported_metric(md))


class TcReleasePassCriteriaTableParserTests(unittest.TestCase):
    """`parse_tc_release_pass_criteria_table` returns `{headers, rows}`
    where rows are dicts keyed by header name."""

    def test_one_row_table_wl01_shape(self):
        md = """### TC-Release: Headline

**Pass criteria** (1 row; 80% target = release headline):

| Mode | ctx_avg | round_BW (MB) | TPS target |
|---|---:|---:|---:|
| MTP k=2 | 640 | 4,831.62 | **48.5 tok/s** |
"""
        out = case_gen.parse_tc_release_pass_criteria_table(md)
        self.assertIsNotNone(out)
        self.assertEqual(
            out["headers"], ["Mode", "ctx_avg", "round_BW (MB)", "TPS target"]
        )
        self.assertEqual(len(out["rows"]), 1)
        self.assertEqual(out["rows"][0]["Mode"], "MTP k=2")
        self.assertEqual(out["rows"][0]["ctx_avg"], "640")
        self.assertEqual(out["rows"][0]["TPS target"], "48.5 tok/s")

    def test_two_row_table_wl04_ar_plus_mtp_shape(self):
        md = """### TC-Release: Headline

**Pass criteria** (2-row paired comparison):

| Mode | ctx_avg | ms | TPS target |
|---|---:|---:|---:|
| AR baseline | 8442 | 34.03 | **29.4 tok/s** |
| MTP k=2 | 8442 | 63.23 | **44.1 tok/s** |
"""
        out = case_gen.parse_tc_release_pass_criteria_table(md)
        self.assertIsNotNone(out)
        self.assertEqual(len(out["rows"]), 2)
        self.assertEqual(out["rows"][0]["Mode"], "AR baseline")
        self.assertEqual(out["rows"][0]["TPS target"], "29.4 tok/s")
        self.assertEqual(out["rows"][1]["Mode"], "MTP k=2")
        self.assertEqual(out["rows"][1]["TPS target"], "44.1 tok/s")

    def test_bold_markers_stripped_from_cells(self):
        md = """### TC-Release: Headline

**Pass criteria**:

| **Mode** | **TPS** |
|---|---|
| **MTP** | **48.5 tok/s** |
"""
        out = case_gen.parse_tc_release_pass_criteria_table(md)
        self.assertIsNotNone(out)
        self.assertEqual(out["headers"], ["Mode", "TPS"])
        self.assertEqual(out["rows"][0]["Mode"], "MTP")
        self.assertEqual(out["rows"][0]["TPS"], "48.5 tok/s")

    def test_no_table_returns_none(self):
        md = """### TC-Release: Headline

**Pass criteria**: see Reported metric below.

**Reported metric**: 48.5 tok/s.
"""
        self.assertIsNone(case_gen.parse_tc_release_pass_criteria_table(md))

    def test_no_tc_release_block_returns_none(self):
        md = """### TC-01: Not the release TC

**Pass criteria**:

| Mode | TPS |
|---|---|
| AR | 30 |
"""
        self.assertIsNone(case_gen.parse_tc_release_pass_criteria_table(md))


class TcReleaseTitleExtractionTests(unittest.TestCase):
    """The `### TC-Release: <title>` heading suffix is extracted by
    `_slice_tc_release_block` and surfaced as `tc_release["title"]`."""

    def test_simple_title(self):
        md = """### TC-Release: Cache-Hit TTFT Boost (Release Headline)

**Purpose**: foo.
"""
        out = case_gen.parse_tc_release(md)
        self.assertIsNotNone(out)
        self.assertEqual(out["title"], "Cache-Hit TTFT Boost (Release Headline)")

    def test_case_insensitive_heading(self):
        # Accepts `TC-release`, `TC-Release`, `TC-RELEASE`.
        md = """### tc-release: lowercase form

**Purpose**: foo.
"""
        out = case_gen.parse_tc_release(md)
        self.assertIsNotNone(out)
        self.assertEqual(out["title"], "lowercase form")

    def test_h4_depth_accepted(self):
        md = """#### TC-Release: Deeper nesting

**Purpose**: foo.
"""
        out = case_gen.parse_tc_release(md)
        self.assertIsNotNone(out)
        self.assertEqual(out["title"], "Deeper nesting")


class BuildPlanTcReleaseIntegrationTests(unittest.TestCase):
    """Full `parse_md` integration on a WL fixture: all 4 tc_release
    sub-fields are populated and surface on the plan + skeleton."""

    def test_parse_md_carries_tc_release_dict(self):
        md = """---
wl_id: WL-99
wl_name: WL-99 (test fixture)
---

## Summary

| Property | Value |
|---|---|
| Quantization | Q4_K_M |
| Input / Output | 512 / 256 tokens |
| Turns | 1 |
| Concurrency | single |
| Cache State | cold start |

## 10. Test Cases

### TC-Release: Fixture Headline

**Purpose**: Fixture purpose paragraph for integration testing.

**Target**: 80% × @105 GB/s.

**Parameters** (fixed):
- Input / Output: 512 / 256

**Pass criteria** (1 row):

| Mode | TPS target |
|---|---|
| MTP k=2 | **48.5 tok/s** |

**Reported metric**: Fixture reported metric paragraph.
"""
        analysis = case_gen.parse_md(md)
        self.assertIn("tc_release", analysis)
        tcr = analysis["tc_release"]
        self.assertIsNotNone(tcr)
        self.assertEqual(tcr["title"], "Fixture Headline")
        self.assertEqual(
            tcr["purpose"],
            "Fixture purpose paragraph for integration testing.",
        )
        self.assertEqual(tcr["reported_metric"], ["Fixture reported metric paragraph."])
        self.assertIsNotNone(tcr["pass_criteria_table"])
        self.assertEqual(tcr["pass_criteria_table"]["headers"], ["Mode", "TPS target"])
        self.assertEqual(
            tcr["pass_criteria_table"]["rows"],
            [{"Mode": "MTP k=2", "TPS target": "48.5 tok/s"}],
        )

    def test_build_plan_surfaces_tc_release_on_plan_and_skeleton(self):
        md = """---
wl_id: WL-99
wl_name: WL-99 (test fixture)
---

## Summary

| Property | Value |
|---|---|
| Quantization | Q4_K_M |
| Input / Output | 512 / 256 tokens |
| Turns | 1 |
| Concurrency | single |
| Cache State | cold start |

## 10. Test Cases

### TC-Release: Fixture Headline

**Purpose**: Fixture purpose.

**Pass criteria**:

| Mode | TPS |
|---|---|
| MTP | **48.5 tok/s** |

**Reported metric**: Fixture metric.
"""
        wl = {
            "wl_id": "WL-99",
            "wl_name": "WL-99 (test fixture)",
            "md_path": "workloads/def/wl-99.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        plan, _ = case_gen.build_plan(wl, analysis, iters=3, advanced_features=[])
        # Plan carries the dict at top-level.
        self.assertIn("tc_release", plan)
        self.assertEqual(plan["tc_release"]["title"], "Fixture Headline")
        # Skeleton mirrors it under analysis.
        skel = case_gen.build_wl_skeleton(analysis)
        self.assertIn("tc_release", skel["analysis"])
        self.assertEqual(skel["analysis"]["tc_release"]["title"], "Fixture Headline")
        self.assertEqual(
            skel["analysis"]["tc_release"]["reported_metric"],
            ["Fixture metric."],
        )

    def test_parse_md_returns_none_tc_release_when_block_absent(self):
        md = """---
wl_id: WL-98
wl_name: WL-98 (no release TC)
---

## Summary

| Property | Value |
|---|---|
| Quantization | Q4_K_M |
| Input / Output | 512 / 256 tokens |
| Turns | 1 |
| Concurrency | single |
| Cache State | cold start |

## 10. Test Cases

### TC-01: Other TC

**Purpose**: Only a non-release TC here.
"""
        analysis = case_gen.parse_md(md)
        self.assertIsNone(analysis["tc_release"])


# -- Round 5 -- WL-04 / WL-06 / WL-07 special-case generation tests --


class Wl04ArSkipTest(unittest.TestCase):
    """WL-04 AR baseline row stays in `pass_criteria_table.rows` (with
    `skip_run: True` marker) but is excluded from `sub_cases` — the AR
    target is read by render-time from the table cell, not measured."""

    def test_wl04_md_yields_one_sub_case_and_two_rows_with_ar_skip(self):
        wl04_md_path = REPO_ROOT / "workloads" / "def" / "wl-04-coding-assistant.md"
        md = wl04_md_path.read_text(encoding="utf-8")
        wl = {
            "wl_id": "WL-04",
            "wl_name": "WL-04 (Coding Assistant)",
            "md_path": "workloads/def/wl-04-coding-assistant.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        adv = case_gen.parse_advanced_features(md)
        plan, _ = case_gen.build_plan(wl, analysis, iters=3, advanced_features=adv)

        # The pass_criteria_table keeps BOTH rows.
        tcr = plan["tc_release"]
        self.assertIsNotNone(tcr)
        rows = tcr["pass_criteria_table"]["rows"]
        self.assertEqual(len(rows), 2)
        # Find the AR baseline row + the MTP row.
        ar_row = next((r for r in rows if r.get("Mode") == "AR baseline"), None)
        mtp_row = next((r for r in rows if "MTP" in (r.get("Mode") or "")), None)
        self.assertIsNotNone(ar_row, "AR baseline row missing from pass_criteria_table")
        self.assertIsNotNone(mtp_row, "MTP k=2 row missing from pass_criteria_table")
        self.assertTrue(ar_row.get("skip_run"), "AR baseline must carry skip_run=True")
        self.assertFalse(mtp_row.get("skip_run", False), "MTP row must NOT carry skip_run")

        # sub_cases has exactly 1 entry (the MTP k=2 row).
        self.assertEqual(len(plan["test_cases"]), 1)
        sub_cases = plan["test_cases"][0]["sub_cases"]
        self.assertEqual(
            len(sub_cases), 1,
            f"expected 1 runnable sub_case after AR skip; got {len(sub_cases)}",
        )


class Wl06SequencedSubCasesTest(unittest.TestCase):
    """WL-06 emits 2 sequenced sub_cases (cold + cache_hit) with inline
    prompts sharing an IDENTICAL article and DIFFERING questions."""

    def test_wl06_md_yields_two_sequenced_sub_cases(self):
        wl06_md_path = REPO_ROOT / "workloads" / "def" / "wl-06-cache-hit-latency.md"
        md = wl06_md_path.read_text(encoding="utf-8")
        wl = {
            "wl_id": "WL-06",
            "wl_name": "WL-06 (Cache Hit Latency)",
            "md_path": "workloads/def/wl-06-cache-hit-latency.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        plan, _ = case_gen.build_plan(wl, analysis, iters=3, advanced_features=[])

        self.assertEqual(len(plan["test_cases"]), 1)
        sub_cases = plan["test_cases"][0]["sub_cases"]
        self.assertEqual(len(sub_cases), 2, "WL-06 must emit exactly 2 sub_cases")

        names = [sc.get("name") for sc in sub_cases]
        self.assertEqual(names, ["cold", "cache_hit"])

        # sequence_order is 1 then 2.
        self.assertEqual(sub_cases[0].get("sequence_order"), 1)
        self.assertEqual(sub_cases[1].get("sequence_order"), 2)

        # cache_hit carries shared_prefix_with="cold" so the runner does
        # NOT teardown between sub_cases.
        self.assertEqual(sub_cases[1].get("shared_prefix_with"), "cold")
        # cold has no shared_prefix_with.
        self.assertIsNone(sub_cases[0].get("shared_prefix_with"))

        # Both sub_cases carry a non-empty prompt_text.
        self.assertTrue(sub_cases[0].get("prompt_text"))
        self.assertTrue(sub_cases[1].get("prompt_text"))

        # Article (everything before "\n\nQuestion:") MUST be identical
        # so the radix cache covers the article portion.
        cold_prompt = sub_cases[0]["prompt_text"]
        warm_prompt = sub_cases[1]["prompt_text"]
        cold_article = cold_prompt.split("\n\nQuestion:", 1)[0]
        warm_article = warm_prompt.split("\n\nQuestion:", 1)[0]
        self.assertEqual(
            cold_article, warm_article,
            "WL-06 article portion must be byte-identical across cold + cache_hit",
        )

        # Questions MUST differ so the cache hit only covers the article.
        cold_q = cold_prompt[len(cold_article):]
        warm_q = warm_prompt[len(warm_article):]
        self.assertNotEqual(
            cold_q, warm_q,
            "WL-06 question portions must differ to surface the cache hit on the article only",
        )


class Wl07ArmSubCasesTest(unittest.TestCase):
    """WL-07 emits 2 sub_cases (hit_arm + miss_arm) with concurrency=4
    batched prompts; miss_arm carries `restart_server_before=True` so
    the orchestrator teardown+respawns the engine between arms."""

    def test_wl07_md_yields_two_arm_sub_cases(self):
        wl07_md_path = REPO_ROOT / "workloads" / "def" / "wl-07-parallel-sessions.md"
        md = wl07_md_path.read_text(encoding="utf-8")
        wl = {
            "wl_id": "WL-07",
            "wl_name": "WL-07 (Parallel Sessions)",
            "md_path": "workloads/def/wl-07-parallel-sessions.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        plan, _ = case_gen.build_plan(wl, analysis, iters=3, advanced_features=[])

        self.assertEqual(len(plan["test_cases"]), 1)
        sub_cases = plan["test_cases"][0]["sub_cases"]
        self.assertEqual(len(sub_cases), 2, "WL-07 must emit exactly 2 sub_cases")

        names = [sc.get("name") for sc in sub_cases]
        self.assertEqual(names, ["hit_arm", "miss_arm"])

        # Both arms have concurrency=4.
        self.assertEqual(sub_cases[0].get("concurrency"), 4)
        self.assertEqual(sub_cases[1].get("concurrency"), 4)

        # miss_arm requests engine restart; hit_arm does not.
        self.assertTrue(sub_cases[1].get("restart_server_before"))
        self.assertFalse(sub_cases[0].get("restart_server_before", False))

        # Each arm has exactly 4 prompts.
        hit_prompts = sub_cases[0].get("prompts") or []
        miss_prompts = sub_cases[1].get("prompts") or []
        self.assertEqual(len(hit_prompts), 4)
        self.assertEqual(len(miss_prompts), 4)

        # hit_arm: first 7,000 chars across all 4 are byte-identical (the
        # 7,500-token shared prefix dominates).
        first7k = [p[:7000] for p in hit_prompts]
        self.assertTrue(
            all(s == first7k[0] for s in first7k),
            "WL-07 hit_arm: first 7,000 chars across all 4 prompts must match (shared prefix)",
        )

        # miss_arm: first 1,000 chars across the first 2 prompts differ.
        self.assertNotEqual(
            miss_prompts[0][:1000], miss_prompts[1][:1000],
            "WL-07 miss_arm: first 1,000 chars must differ across sessions to defeat radix prefix matching",
        )

    def test_wl07_miss_arm_prompts_carry_unique_session_seed(self):
        """FIX-3: each miss_arm prompt MUST start with a deterministic
        per-session seed token of the form `<session-{i}-{uuid}>` so
        radix divergence is guaranteed at the first user-content byte,
        regardless of any text-body rotation.

        The hit_arm prompts must NOT carry the seed prefix -- they're
        supposed to share the leading prefix so the radix cache hits.
        """
        import re
        wl07_md_path = REPO_ROOT / "workloads" / "def" / "wl-07-parallel-sessions.md"
        md = wl07_md_path.read_text(encoding="utf-8")
        wl = {
            "wl_id": "WL-07",
            "wl_name": "WL-07 (Parallel Sessions)",
            "md_path": "workloads/def/wl-07-parallel-sessions.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        plan, _ = case_gen.build_plan(wl, analysis, iters=3, advanced_features=[])
        sub_cases = plan["test_cases"][0]["sub_cases"]
        hit_prompts = sub_cases[0]["prompts"]
        miss_prompts = sub_cases[1]["prompts"]

        # Every miss-arm prompt starts with the seed prefix.
        for i, p in enumerate(miss_prompts):
            self.assertTrue(
                p.startswith("<session-"),
                f"miss_arm session {i} must start with '<session-' prefix; got {p[:60]!r}",
            )

        # Per-session seeds are pairwise distinct. Extract the seed token
        # via the same regex that defines its shape.
        seed_re = re.compile(r"^<session-(\d+)-([0-9a-f-]+)>")
        seeds = set()
        for i, p in enumerate(miss_prompts):
            m = seed_re.match(p)
            self.assertIsNotNone(m, f"miss_arm session {i} prefix did not match seed shape")
            seeds.add(m.group(0))
        self.assertEqual(
            len(seeds), 4,
            f"all 4 miss_arm session seeds must be pairwise distinct; got {len(seeds)} unique values",
        )

        # hit_arm prompts must NOT carry the seed prefix.
        for i, p in enumerate(hit_prompts):
            self.assertFalse(
                p.startswith("<session-"),
                f"hit_arm session {i} must NOT start with '<session-'; prompt={p[:60]!r}",
            )


class Wl06RequestEnvelopeTest(unittest.TestCase):
    """FIX-4: WL-06 cold + cache_hit sub_cases must share an identical
    request envelope (max_tokens / temperature / system / concurrency).
    The only intentional differences are the question portion of the
    user prompt and the `name` / `sequence_order` / `shared_prefix_with`
    identity fields. If any envelope field diverged, the radix cache
    would not hit as designed -- byte-identical articles are necessary
    but not sufficient.
    """

    def test_wl06_sub_cases_have_identical_request_envelope(self):
        wl06_md_path = REPO_ROOT / "workloads" / "def" / "wl-06-cache-hit-latency.md"
        md = wl06_md_path.read_text(encoding="utf-8")
        wl = {
            "wl_id": "WL-06",
            "wl_name": "WL-06 (Cache Hit Latency)",
            "md_path": "workloads/def/wl-06-cache-hit-latency.md",
            "_text": md,
        }
        analysis = case_gen.parse_md(md)
        plan, _ = case_gen.build_plan(wl, analysis, iters=3, advanced_features=[])
        sub_cases = plan["test_cases"][0]["sub_cases"]
        self.assertEqual(len(sub_cases), 2)
        cold, warm = sub_cases[0], sub_cases[1]

        # max_tokens identical (the renderer reads ttft, but max_tokens
        # gates how many tokens the engine decodes; diverging values
        # would change which iter prevails and could mask the cache hit
        # behavior we're measuring).
        self.assertEqual(cold.get("max_tokens"), warm.get("max_tokens"))
        # Also check the per-sub_case `expected_output_tokens` mirror.
        self.assertEqual(
            cold.get("expected_output_tokens"), warm.get("expected_output_tokens")
        )

        # temperature identical -- a different temperature would change
        # sampling behavior and pollute the cache-hit comparison.
        self.assertEqual(cold.get("temperature"), warm.get("temperature"))

        # System prompt identical. The system message lives at
        # sub_case.messages[0] for OpenAI WLs (WL-06 routes to OpenAI;
        # `coding` regex misses on "Cache Hit Latency").
        cold_msgs = cold.get("messages") or []
        warm_msgs = warm.get("messages") or []
        cold_sys = next((m for m in cold_msgs if m.get("role") == "system"), None)
        warm_sys = next((m for m in warm_msgs if m.get("role") == "system"), None)
        self.assertEqual(cold_sys, warm_sys)

        # Concurrency identical (WL-06 is single-session, so both should
        # default to None or 1; either way they must match).
        self.assertEqual(cold.get("concurrency"), warm.get("concurrency"))


class TiktokenSynthesisTest(unittest.TestCase):
    """FIX-7: `_synthesize_article(target_tokens=N)` MUST produce a
    string whose cl100k_base token count is approximately N (within
    +/-2 tokens for boundary effects). This is the deterministic design
    figure the prompt-sizing code relies on.
    """

    def test_synthesize_article_matches_cl100k_token_count(self):
        try:
            import tiktoken  # type: ignore
        except ImportError:
            self.skipTest("tiktoken not installed; can't verify exact token count")
        enc = tiktoken.get_encoding("cl100k_base")
        text = case_gen._synthesize_article(500)
        n = len(enc.encode(text))
        self.assertAlmostEqual(
            n, 500, delta=2,
            msg=f"expected ~500 cl100k tokens, got {n}",
        )


class BuildSessionWorkloadsTests(unittest.TestCase):
    """build_session carries the WL set as A6 run-intent when supplied."""

    def test_workloads_included_sorted_deduped(self) -> None:
        session = case_gen.build_session(
            "http://127.0.0.1:8080", "Q4_K_M", 3,
            workloads=["WL-02", "WL-01", "WL-02"],
        )
        self.assertEqual(session["workloads"], ["WL-01", "WL-02"])

    def test_workloads_omitted_when_absent(self) -> None:
        session = case_gen.build_session("http://127.0.0.1:8080", "Q4_K_M", 3)
        self.assertNotIn("workloads", session)

    def test_workloads_omitted_when_empty(self) -> None:
        session = case_gen.build_session(
            "http://127.0.0.1:8080", "Q4_K_M", 3, workloads=[]
        )
        self.assertNotIn("workloads", session)


if __name__ == "__main__":
    unittest.main()
