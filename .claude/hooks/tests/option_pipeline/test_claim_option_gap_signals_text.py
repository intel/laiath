#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Text checks of `docs/harness/claim-option-gap-signals.md`, the signal document of the claim ledger and the option pipeline.

  * The signals SIG-1, SIG-2, SIG-4, SIG-5 and SIG-6 each have a table row.
  * The five read-only measurement commands (four `jq` lines on the claim ledger, one `jq` line on the option-pipeline
    events, and `decide.py list`) are present.
  * The replay table has its header row.
  * The failed-mechanism-step paragraph is present.
  * The provisional values section holds the registration window ceiling row, the weakness clause for that window, the
    reroute example, the claim-ledger form of the gate event and the counting note for these two areas.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_claim_option_gap_signals_text.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa: E402

SIGNALS_DOC = "docs/harness/claim-option-gap-signals.md"


def read(rel):
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as f:
        return f.read()


def signals_section(text):
    """The text between the Signals heading and the Replay heading."""
    head = text.index("\n## Signals\n")
    tail = text.index("\n## Replay\n")
    return text[head:tail]


def norm(text):
    """Collapse whitespace so a sentence can wrap across lines."""
    return re.sub(r"\s+", " ", text)


class SignalTable(unittest.TestCase):
    def test_each_listed_signal_has_a_table_row(self):
        rows = [ln for ln in signals_section(read(SIGNALS_DOC)).splitlines() if ln.startswith("|")]
        for sig in ("SIG-1", "SIG-2", "SIG-4", "SIG-5", "SIG-6"):
            self.assertTrue(
                any(re.match(r"\|\s*%s\s*\|" % sig, ln) for ln in rows),
                "no table row for %s" % sig,
            )

    def test_claim_ledger_sources_of_the_two_generic_signals_have_rows(self):
        rows = [ln for ln in signals_section(read(SIGNALS_DOC)).splitlines() if ln.startswith("|")]
        for name in ("SIG-3 source", "SIG-7 source"):
            self.assertTrue(
                any(re.match(r"\|\s*%s\s*\|" % name, ln) for ln in rows),
                "no table row for %s" % name,
            )


class MeasurementCommands(unittest.TestCase):
    COMMANDS = (
        """jq -c 'select(.kind=="hold_block" or .kind=="guard_denied") | [.seq,.kind,.owner,.ts]' <ledger>""",
        """jq -c 'select(.kind=="hook_gap") | [.seq,.ts,.data]' <ledger>""",
        """jq -c 'select(.kind=="declared") | [.seq,.claim_id,.owner,.ts]' <ledger>""",
        """jq -c 'select(.kind=="verdict") | [.seq,.claim_id,.data.model,.data.verdict,.data.seat,.ts]' <ledger>""",
        """jq -c '{ts,stage,tier,surface,outcome}' .laiath/.option-pipeline/events.jsonl""",
        """python .laiath/scripts/decide.py list""",
    )

    def test_each_measurement_command_is_present(self):
        text = read(SIGNALS_DOC)
        for cmd in self.COMMANDS:
            self.assertIn(cmd, text)


class ReplayAndMechanismStep(unittest.TestCase):
    def test_replay_table_header_row_is_present(self):
        self.assertIn("| trigger | would have fired at | basis |", read(SIGNALS_DOC))

    def test_failed_mechanism_step_paragraph_is_present(self):
        text = norm(read(SIGNALS_DOC))
        self.assertIn(
            "Claim-audit and option-pipeline gaps follow the same schema. Add to the row the mechanism step that failed "
            "(which call, which hook decision, which file the hook read), because the fix session for those two areas "
            "works from the mechanism flow.",
            text,
        )


PROVISIONAL_HEADING = "\n## Provisional values and reroute example\n"


def provisional_section(text):
    """The text from the provisional values heading to the end of the document."""
    return text[text.index(PROVISIONAL_HEADING):]


class ProvisionalValuesAndReroute(unittest.TestCase):
    def test_registration_window_ceiling_row_is_present(self):
        rows = [ln for ln in provisional_section(read(SIGNALS_DOC)).splitlines() if ln.startswith("|")]
        self.assertTrue(
            any(
                re.match(r"\|\s*registration-call response window\s*\|\s*60 s\s*\|\s*SIG-2\b.*provisional", ln)
                for ln in rows
            ),
            "no ceiling row for the registration-call response window",
        )

    def test_author_hold_ceiling_row_is_present(self):
        rows = [ln for ln in provisional_section(read(SIGNALS_DOC)).splitlines() if ln.startswith("|")]
        self.assertIn(
            "| author hold ceiling (same actor, same stop) | 3 | the current harness value is 5 "
            "(`C8_author_hold_ceiling`); the pause policy proposes 3 |",
            [" ".join(ln.split()) for ln in rows],
        )

    def test_registration_window_is_named_a_guess(self):
        self.assertIn(
            "the 60 s window in SIG-2 is a guess",
            norm(provisional_section(read(SIGNALS_DOC))),
        )

    def test_reroute_example_for_an_author_that_cannot_register_is_present(self):
        self.assertIn(
            "when an author cannot register claims, main may register them as a documented reroute of an actor stop.",
            norm(provisional_section(read(SIGNALS_DOC))),
        )

    def test_gate_event_has_its_claim_ledger_form(self):
        self.assertIn(
            "a hook-originated block or hold (a PreToolUse deny, a Stop hold, a `hold_block`, a `guard_denied`)",
            norm(provisional_section(read(SIGNALS_DOC))),
        )

    def test_counting_note_covers_any_area_not_only_these_two(self):
        self.assertIn(
            "P6 counts new root causes of any area, not only the claim auditor and the option pipeline.",
            norm(provisional_section(read(SIGNALS_DOC))),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
