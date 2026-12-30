#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The user-pause / user-question release is bound to ONE closing per typed message (`_valid_pause.user_msg_release`).
Replays the incident: an opinion question is answered by closing 1 (released); closing 2 (a later transcript state, same typed
message, ready ledger work, no live id) is held by all three sites: `_valid_pause.check`, `analyze_stop`, `nopause_state`.
Positive control: `test_control_new_message_releases_again` (a new typed message restores the release; without the binding
closing 2 would also be released, which `test_incident_replay` fails on). Every loop is `range(<literal>)`; nothing is spawned.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_user_msg_binding.py
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _option_pipeline as OP  # noqa: E402
import _valid_pause as VP  # noqa: E402

SID = "sess-umb"
OPEN = {"items": ["t9"], "untriaged": [], "gaps": [], "key": "k1"}


def iso(age_s):
    return (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_s)).isoformat()


def user(text, uuid="u1", **kw):
    e = {"type": "user", "timestamp": iso(3), "message": {"role": "user", "content": text}}
    if uuid is not None:
        e["uuid"] = uuid
    e.update(kw)
    return e


def asst(text, uuid):
    return {"type": "assistant", "uuid": uuid, "timestamp": iso(1),
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.tp = os.path.join(self.root, "proj", SID + ".jsonl")
        os.makedirs(os.path.dirname(self.tp))
        self.recs = []

    def write(self, *recs):
        self.recs.extend(recs)
        with open(self.tp, "w") as f:
            for r in self.recs:
                f.write(json.dumps(r) + "\n")

    def vp(self, role="main"):
        p = {"session_id": SID, "cwd": self.root, "transcript_path": self.tp}
        return VP.valid_pause(p, role, base=self.root)

    def rel(self, entries=None):
        return VP.user_msg_release(self.root, SID, self.recs if entries is None else entries, VP.entries_sig(self.recs if entries is None else entries))


class IncidentTests(Base):
    def test_incident_replay(self):
        self.write(user("what do you think about X?"), asst("My opinion: do Y.", "a1"))
        p1 = self.vp()
        self.assertEqual(p1.kind, "user-pause")
        self.assertTrue(p1.extra["user_msg"])
        self.write(asst("Remaining: t9.", "a2"))
        self.assertIsNone(self.vp())                                   # closing 2: same typed message, new state: held

    def test_incident_other_two_sites(self):
        self.write(user("your opinion?"), asst("My opinion: do Y.", "a1"))
        with mock.patch.object(OP, "open_work_state", return_value=OPEN):
            self.assertIsNone(OP.nopause_state("Remaining: t9.", self.recs, self.root, SID))      # closing 1: question releases
            self.assertTrue(OP._user_msg_released(self.root, SID, self.recs))
            self.write(asst("Remaining: t9.", "a2"))
            st = OP.nopause_state("Remaining: t9.", self.recs, self.root, SID)
            self.assertIsNotNone(st)                                                          # closing 2: held
            self.assertFalse(OP._user_msg_released(self.root, SID, self.recs))

    def test_negative_twin_live_id_not_held(self):
        self.write(user("what do you think?"), asst("opinion", "a1"))
        self.vp()
        self.write(asst("Waiting on agent a1122334455667788.", "a2"))
        with mock.patch.object(OP, "open_work_state", return_value=OPEN):
            self.assertIsNone(OP.nopause_state("Waiting on agent a1122334455667788.", self.recs, self.root, SID))

    def test_control_new_message_releases_again(self):
        self.write(user("what do you think?"), asst("opinion", "a1"))
        self.assertEqual(self.vp().kind, "user-pause")
        self.write(asst("more", "a2"))
        self.assertIsNone(self.vp())
        self.write(user("pause here", uuid="u2"), asst("ok", "a3"))
        self.assertEqual(self.vp().kind, "user-pause")


class IdempotenceAndFailOpen(Base):
    def test_same_sig_is_idempotent(self):
        self.write(user("what do you think?"), asst("opinion", "a1"))
        for _ in range(3):
            self.assertTrue(self.rel()[0])

    def test_no_uuid_uses_timestamp_key(self):
        self.write(user("what do you think?", uuid=None), asst("opinion", "a1"))
        self.assertTrue(self.rel()[0])
        self.write(asst("x", "a2"))
        self.assertFalse(self.rel()[0])

    def test_no_typed_message_fails_open(self):
        self.write(asst("x", "a1"))
        self.assertEqual(self.rel(), (True, None, None))

    def test_compaction_summary_is_not_a_message(self):
        self.write(user("what do you think?"), asst("opinion", "a1"))
        self.assertTrue(self.rel()[0])
        self.write(user("This session is being continued from a previous conversation", uuid="u9"), asst("again", "a2"))
        self.assertFalse(self.rel()[0])                                # still the consumed message, no re-release

    def test_unreadable_state_fails_open(self):
        self.write(user("what do you think?"), asst("opinion", "a1"))
        self.rel()
        d = os.path.join(self.root, ".laiath", ".option-pipeline", "valid-pause", SID + ".json")
        with open(d, "w") as f:
            f.write("{not json")
        self.write(asst("x", "a2"))
        self.assertTrue(self.rel()[0])

    def test_no_sid_fails_open(self):
        self.write(user("q?"), asst("a", "a1"))
        self.assertTrue(VP.user_msg_release(self.root, None, self.recs, "s")[0])
        self.assertTrue(VP.user_msg_release(None, SID, self.recs, "s")[0])

    def test_msgs_capped(self):
        for i in range(20):
            self.recs = [user("m%d?" % i, uuid="u%d" % i), asst("a", "a%d" % i)]
            self.rel()
        p = VP._counter_path(self.root, SID)
        self.assertEqual(len(VP._read_counter(p)["msgs"]), VP.MSGS_CAP)

    def test_wrapper_equality(self):
        es = [user("hello"), asst("x", "a1")]
        self.assertEqual(OP.last_real_user_text(es), OP.last_real_user_entry(es)[0])
        self.assertIsNone(OP.last_real_user_text([asst("x", "a1")]))


class PauseExtra(Base):
    def test_four_arg_ctor(self):
        p = VP.Pause("live-agent", ("a",), 1, "src")
        self.assertEqual(p.extra, {})

    def test_extra_fields(self):
        self.write(user("pause here"), asst("ok", "a1"))
        with mock.patch.object(OP, "open_work_state", return_value=OPEN):
            p = self.vp()
        self.assertEqual(p.extra["open_work"], 1)
        self.assertEqual(len(p.extra["user_msg"]), 16)

    def test_open_work_none_on_failure(self):
        self.write(user("pause here"), asst("ok", "a1"))
        with mock.patch.object(OP, "open_work_state", side_effect=RuntimeError("x")):
            self.assertIsNone(self.vp().extra["open_work"])


if __name__ == "__main__":
    unittest.main()
