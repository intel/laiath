# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""dod_ok: the shared Definition-of-done check."""

from __future__ import annotations

from dod import dod_ok

LONG = "Each item is committed with tests."


def test_present_and_long_enough():
    assert dod_ok("# T\n\n## Definition of done\n\n" + LONG + "\n")


def test_too_short():
    assert not dod_ok("## Definition of done\n\nshort\n")


def test_absent():
    assert not dod_ok("# T\n\n## Goal\n\n" + LONG + "\n")


def test_content_cut_at_next_heading():
    assert not dod_ok("## Definition of done\n\nshort\n\n## Not decided\n\n" + LONG + "\n")


def test_case_variants():
    assert dod_ok("## DEFINITION OF DONE\n\n" + LONG)
    assert dod_ok("##   definition of done  \n" + LONG)


def test_positive_control_mutated_heading():
    assert not dod_ok("## Definition of doneness\n\n" + LONG)
