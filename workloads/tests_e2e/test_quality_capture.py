# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for quality_capture.write_quality_report().

Pure-framework test (no GPU / no server / no model): validates the
quality-*.json schema, filename derivation, judge:null seeding, and the
empty-interactions short-circuit. Module-level pytestmark satisfies the
conftest marker validator (laiath/crates/laiath-test-macros/docs/test-markers-schema.md; K-083 ID
retired) that runs over every test in tests_e2e/.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.wl(["ALL"]),
    pytest.mark.suite(["Pre-Checkin"]),
    pytest.mark.tier("T1"),
    pytest.mark.status("active"),
    pytest.mark.needs_gpu("no"),
    pytest.mark.model(["model-agnostic"]),
]

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import quality_capture  # noqa: E402


class WriteQualityReportTest(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.dir = Path(tempfile.mkdtemp())

    def test_empty_interactions_writes_nothing(self):
        out = quality_capture.write_quality_report(
            self.dir, kind="WL", stem="WL-01-primary", model="m", interactions=[])
        self.assertIsNone(out)
        self.assertEqual(list(self.dir.glob("quality-*.json")), [])

    def test_schema_and_filename(self):
        out = quality_capture.write_quality_report(
            self.dir, kind="perf-sweep", stem="perf-sweep-8k", model="Qwen-X",
            interactions=[{
                "input_messages": [{"role": "user", "content": "hi"}],
                "output": "hello there",
                "finish_reason": "stop",
                "max_tokens": 256,
            }],
        )
        self.assertEqual(out.name, "quality-perf-sweep-8k.json")
        doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(doc["kind"], "perf-sweep")
        self.assertEqual(doc["ident"], "perf-sweep-8k")
        self.assertEqual(doc["model"], "Qwen-X")
        self.assertEqual(doc["schema_version"], quality_capture.SCHEMA_VERSION)
        it = doc["interactions"][0]
        self.assertEqual(it["index"], 0)
        self.assertEqual(it["output"], "hello there")
        self.assertEqual(it["finish_reason"], "stop")
        self.assertEqual(it["max_tokens"], 256)  # passed through for the judge
        # Diagnostic discriminators default to null when not supplied.
        self.assertIsNone(it["finish_reason_detail"])
        self.assertIsNone(it["error"])
        self.assertIsNone(it["judge"])  # seeded null for the judge stage

    def test_cancel_diagnostics_passed_through(self):
        # A server-error cancel must carry its discriminators so the judge can
        # tell it apart from a benign cancel / token-budget truncation.
        out = quality_capture.write_quality_report(
            self.dir, kind="WL", stem="WL-08-tc-release", model="m",
            interactions=[{
                "input_messages": [{"role": "user", "content": "hi"}],
                "output": "partial...", "finish_reason": "cancelled",
                "finish_reason_detail": "server_internal_error",
                "error": "server_internal_error: engine aborted", "max_tokens": 512,
            }],
        )
        it = json.loads(out.read_text(encoding="utf-8"))["interactions"][0]
        self.assertEqual(it["finish_reason"], "cancelled")
        self.assertEqual(it["finish_reason_detail"], "server_internal_error")
        self.assertEqual(it["error"], "server_internal_error: engine aborted")

    def test_tool_calls_round_trip(self):
        # A tool-call turn returns blank prose output; the assembled tool_calls
        # must round-trip so the judge sees it as a valid (non-empty) response.
        out = quality_capture.write_quality_report(
            self.dir, kind="WL", stem="WL-04-tool", model="m",
            interactions=[quality_capture.make_interaction(
                0, [{"role": "user", "content": "weather in Paris?"}], "",
                "tool_calls",
                tool_calls=[{"id": "c1", "function": {
                    "name": "get_weather", "arguments": "{}"}}])],
        )
        it = json.loads(out.read_text(encoding="utf-8"))["interactions"][0]
        self.assertEqual(it["finish_reason"], "tool_calls")
        self.assertEqual(it["tool_calls"][0]["function"]["name"], "get_weather")

    def test_missing_tool_calls_normalized_to_none(self):
        # A raw-dict interaction without tool_calls normalizes the field to None.
        out = quality_capture.write_quality_report(
            self.dir, kind="WL", stem="WL-01-x", model="m",
            interactions=[{"input_messages": [{"role": "user", "content": "a"}],
                           "output": "x", "finish_reason": "stop"}])
        it = json.loads(out.read_text(encoding="utf-8"))["interactions"][0]
        self.assertIsNone(it["tool_calls"])

    def test_wl_stem_and_indices(self):
        out = quality_capture.write_quality_report(
            self.dir, kind="WL", stem="WL-04-prefix-sharing", model="m",
            interactions=[
                {"input_messages": [{"role": "user", "content": "a"}], "output": "x",
                 "finish_reason": "stop"},
                {"input_messages": [{"role": "user", "content": "b"}], "output": "y",
                 "finish_reason": "length"},
            ],
        )
        self.assertEqual(out.name, "quality-WL-04-prefix-sharing.json")
        doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual([i["index"] for i in doc["interactions"]], [0, 1])
        self.assertTrue(all(i["judge"] is None for i in doc["interactions"]))
