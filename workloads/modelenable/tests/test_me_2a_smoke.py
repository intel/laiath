#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests of me_2a_smoke.own_decodes: the stop check reads the C-LOGITS rows of the cell's own request, also
when C-BGLOAD filler requests interleave rows in the same index (V05c, 20261218 run)."""
from __future__ import annotations

import sys
from pathlib import Path

ME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ME))
import me_2a_smoke as m  # noqa: E402

STOP = [200006]


def _rows(seq, prompt_len, toks):
    return [{"phase": "prefill" if i == 0 else "decode", "seq": seq, "pos": prompt_len - 1 + i, "row": None,
             "n_vocab": 0, "chunk": None, "chosen": t} for i, t in enumerate(toks)]


def _interleave(*groups):
    out, k = [], 0
    while any(k < len(g) for g in groups):
        out += [g[k] for g in groups if k < len(g)]
        k += 1
    return out


def test_own_seq_ends_on_stop_while_filler_rows_come_last():
    own = _rows(7, 40, [5, 6, 200006])
    filler_running = [r for r in _rows(3, 29, [1] * 64)[10:]]  # started before the request: no prefill row here
    filler_new = _rows(8, 29, [2] * 30)  # started during the request, still running
    rows = _interleave(own, filler_running, filler_new)
    assert rows[-1]["seq"] != 7  # the old check read this row
    dec, why = m.own_decodes(rows, 40, 2, STOP)
    assert why == "" and dec[-1]["chosen"] == 200006 and all(r["seq"] == 7 for r in dec)
    dec, why = m.own_decodes(rows, 40, 3, STOP)  # completion count with the stop id
    assert dec and dec[-1]["chosen"] == 200006


def test_same_prompt_length_filler_is_told_apart():
    own = _rows(7, 29, [5, 6, 7, 200006])
    finished = _rows(8, 29, [2] * m.BG_ROWS)
    running = _rows(9, 29, [2] * 20)
    dec, why = m.own_decodes(_interleave(own, finished, running), 29, 3, STOP)
    assert why == "" and [r["chosen"] for r in dec] == [6, 7, 200006]


def test_running_filler_with_the_same_partial_count_is_told_apart():
    # V05c 20261218T110213Z add:on:2: own seq 15 = 36 rows ending on 200006; a filler with the same 30-token prompt
    # started during the request and had 36 rows when the response returned (2 candidate seqs before the tie-break).
    own = _rows(15, 30, [5] * 35 + [200006])
    running = _rows(16, 30, [2] * 36)
    dec, why = m.own_decodes(_interleave(own, running), 30, 36, STOP)
    assert why == "" and dec[-1]["chosen"] == 200006 and all(r["seq"] == 15 for r in dec)
    dec, why = m.own_decodes(_interleave(running, own), 30, 35, STOP)
    assert why == "" and all(r["seq"] == 15 for r in dec)


def test_no_or_ambiguous_attribution_fails_closed():
    own = _rows(7, 40, [5, 200006])
    dec, why = m.own_decodes(own, 41, 1, STOP)  # no seq with that prompt length
    assert dec == [] and "0 candidate" in why
    twin = _rows(8, 40, [9, 200006])
    dec, why = m.own_decodes(_interleave(own, twin), 40, 1, STOP)
    assert dec == [] and "2 candidate" in why
    # a request whose own last token is not a stop id is still caught (positive control)
    dec, why = m.own_decodes(_rows(7, 40, [5, 6, 7]), 40, 2, STOP)
    assert dec[-1]["chosen"] not in STOP
