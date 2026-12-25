# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Helper package for the release-notes pipeline (Issue #390).

Modules:
    case_gen -- Step 1: parse WL MDs into plan.json + skeleton WL-NN.json + _session.json
    runner   -- Step 2: dispatch live runs against an engine and merge runtime fields

Per PRD #390 plan.md, these helpers back the five new sibling skills
under .claude/commands/laiath/release-notes-*.md and do NOT touch the
existing /laiath:release-notes skill or its template.
"""
