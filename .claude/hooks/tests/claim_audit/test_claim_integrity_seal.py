#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The keyed row seal of slice S6 (`_claim_ledger.seal_row`, `verify_seals`, `load_key`, the anchor tag `ah` and `sf`), written and tested, NOT
activated (the schema flag `integrity.seal` is false): the round trip through BOTH writers (`append` and `_write_batch` under `transact`), a
sealed row as an ordinary chain link (`read_rows` reports nothing), the flag off (no `s`, no key file, an anchor of two fields), the unsealed
prefix, the exhaustive mutation matrix of the plan (a flipped bit, a deleted row, a reordered pair, a truncated tail, a forged chain without
the key, a replaced anchor, a key swap, a moved `sealed_from`, a sealed-then-stripped ledger) over every position and the random pairs of two
mutations, the one accepted residual (a wholly unsealed ledger with an unkeyed anchor reads as pre-activation), sealed against unsealed fold
equality over the reference-model traces and over every row kind of the schema, the key file (mode, creation race, a FIFO, a directory, a short
file, an unwritable home) and `verify_seals` over hostile rows. The seal names `verify_seals` writes are the schema list `seal_problems`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_seal.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_seal.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import re
import stat
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT, own_seal_key_placement  # noqa: E402

for p in (HOOKS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402

GAP = ("hook_gap", None, None, {"kind": "field_unreadable", "what": "tool_use_id"}, None)
PROBLEM = re.compile(r"seal_(mismatch|missing):seq(\d+|\?)|seal_anchor_mismatch|seal_key_unavailable")


class SealCase(unittest.TestCase):
    seal = True

    def setUp(self):
        own_seal_key_placement(self)            # this class places every key itself (schema path under its own project root, per session); the harness default key is dropped
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.join(os.path.realpath(self._td.name), "proj")
        self.home = os.path.join(os.path.realpath(self._td.name), "home")
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(self.home)
        old_home, old_flag = os.environ.get("HOME"), S.schema()["integrity"]["seal"]
        old_proj = os.environ.get("CLAUDE_PROJECT_DIR")
        os.environ["HOME"] = self.home
        os.environ["CLAUDE_PROJECT_DIR"] = self.root
        S.schema()["integrity"]["seal"] = self.seal

        def restore():
            S.schema()["integrity"]["seal"] = old_flag
            if old_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = old_home
            if old_proj is None:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            else:
                os.environ["CLAUDE_PROJECT_DIR"] = old_proj
        self.addCleanup(restore)
        self.session = "s1"

    # ---- building and tampering -----------------------------------------------------------------------------------------------
    def build(self, n, session=None, start=0):
        """`n` rows through both writers: odd ones by `append`, even ones by `transact` (one or two rows per call)."""
        session = session or self.session
        if S.seal_enabled():
            self.provision(session)
        i = start
        while i < start + n:
            if i % 2:
                L.append(self.root, session, "hook_gap", None, None, {"kind": "field_unreadable", "what": "w%d" % i}, at=float(i))
                i += 1
            else:
                specs = [("hook_gap", None, None, {"kind": "field_unreadable", "what": "w%d" % (i + j)}, float(i + j)) for j in range(min(2, start + n - i))]
                L.transact(self.root, session, lambda rows, fold, specs=specs: (None, specs))
                i += len(specs)
        return self.read()

    def read(self, session=None):
        return L.read_rows(self.root, session or self.session)

    def provision(self, session=None):
        """What the SessionStart provisioner does at `startup` (UD-8): the key of one session. A ledger writer never creates a key."""
        return L.load_key(L.key_path(session=session or self.session), create=True)

    def key(self, session=None):
        return L.load_key(L.key_path(session=session or self.session), create=False)

    def verify(self, session=None):
        session = session or self.session
        rows, _probs = self.read(session)
        return L.verify_seals(rows, self.key(), L.read_anchor(self.root, session))

    def lpath(self, session=None):
        return L.ledger_path(self.root, session or self.session)

    def apath(self, session=None):
        return os.path.join(L.ledger_dir(self.root), (session or self.session) + ".anchor")

    def raw(self):
        with open(self.lpath(), "rb") as f:
            return [json.loads(x) for x in f.read().split(b"\n") if x]

    def put(self, rows, anchor="keep"):
        with open(self.lpath(), "w", encoding="utf-8") as f:
            f.write("".join(L._canon(r) + "\n" for r in rows))
        if anchor != "keep":
            if anchor is None:
                os.remove(self.apath())
            else:
                with open(self.apath(), "w", encoding="utf-8") as f:
                    f.write(json.dumps(anchor))

    @staticmethod
    def rechain(rows):
        """The chain a forger without the key can recompute: `prev` and `h` over the rows as they are (the seals stay what they were)."""
        prev = L.ZERO
        for r in rows:
            r["prev"] = prev
            r["h"] = L._hash(prev, {k: v for k, v in r.items() if k != "h"})
            prev = r["h"]
        return rows

    def unkeyed_anchor(self, rows):
        return {"seq": rows[-1]["seq"], "h": rows[-1]["h"]} if rows else {"seq": 0, "h": L.ZERO}


# ---- round trip ------------------------------------------------------------------------------------------------------------------
class TestRoundTrip(SealCase):
    def test_both_writers_seal_and_the_ledger_verifies(self):
        rows, probs = self.build(7)
        self.assertEqual((len(rows), probs), (7, []))
        self.assertTrue(all(isinstance(r.get("s"), str) and len(r["s"]) == 64 for r in rows))
        self.assertEqual(self.verify(), [])

    def test_append_alone_seals(self):
        self.provision()
        for i in range(4):
            L.append(self.root, "s1", "hook_gap", None, None, {"kind": "field_unreadable", "what": "x"}, at=1.0)
        rows, probs = self.read()
        self.assertEqual((probs, [bool(r.get("s")) for r in rows]), ([], [True] * 4))
        self.assertEqual(self.verify(), [])

    def test_transact_alone_seals_every_row_of_a_batch(self):
        self.provision()
        L.transact(self.root, "s1", lambda rows, fold: (None, [GAP, GAP, GAP]))
        rows, probs = self.read()
        self.assertEqual((probs, [bool(r.get("s")) for r in rows]), ([], [True] * 3))
        self.assertEqual(self.verify(), [])

    def test_a_sealed_row_is_an_ordinary_chain_link(self):
        rows, probs = self.build(5)
        self.assertEqual(probs, [])
        prev = L.ZERO
        for r in rows:
            body = {k: v for k, v in r.items() if k != "h"}
            self.assertEqual((r["prev"], L._hash(prev, body)), (prev, r["h"]))
            self.assertIn("s", body)                        # the hash covers the seal, so `read_rows` verifies it
            prev = r["h"]
        self.assertEqual(F.fold(rows, 100.0).problems, [])

    def test_the_seal_binds_the_row_and_its_chain_position(self):
        rows, _p = self.build(4)
        key = self.key()
        for r in rows:
            body = {k: v for k, v in r.items() if k not in ("s", "h")}
            self.assertEqual(r["s"], hmac.new(key, json.dumps(body, sort_keys=True, separators=(",", ":")).encode(), hashlib.sha256).hexdigest())
            self.assertEqual(L.seal_row(key, {k: v for k, v in r.items() if k not in ("s", "h")}), {k: v for k, v in r.items() if k != "h"})
            for field, new in (("seq", r["seq"] + 100), ("prev", "f" * 64), ("kind", "x"), ("data", {"a": 1}), ("owner", "o"), ("at", 5.5), ("ts", 1.0)):
                self.assertNotEqual(L._seal_hex(key, dict(r, **{field: new})), r["s"], field)

    def test_the_anchor_of_a_sealed_ledger_holds_sf_and_a_keyed_tag(self):
        rows, _p = self.build(5)
        a = L.read_anchor(self.root, self.session)
        self.assertEqual(sorted(a), ["ah", "h", "seq", "sf"])
        self.assertEqual((a["seq"], a["h"], a["sf"]), (rows[-1]["seq"], rows[-1]["h"], 1))
        self.assertEqual(a["ah"], hmac.new(self.key(), ("%d|%s|1" % (a["seq"], a["h"])).encode(), hashlib.sha256).hexdigest())

    def test_the_key_is_32_random_bytes_mode_0600_in_a_0700_directory_under_the_project_laiath_folder(self):
        self.build(1)
        path = L.key_path(session=self.session)
        self.assertEqual(path, os.path.join(self.root, ".laiath", ".claim-audit", "sessions", "s1.key"))
        self.assertEqual(os.path.getsize(path), 32)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(os.path.dirname(path))).st_mode), 0o700)      # the key folder above the per-session folder is owner-only too
        self.assertEqual(os.listdir(os.path.dirname(path)), ["s1.key"])

    def test_the_key_is_under_the_project_laiath_claim_audit_folder_and_nothing_under_home(self):
        self.build(1)
        key_dir = os.path.join(os.path.realpath(self.root), ".laiath", ".claim-audit") + os.sep
        self.assertTrue(os.path.realpath(L.key_path(session=self.session)).startswith(key_dir))
        self.assertTrue(os.path.realpath(L.key_path()).startswith(key_dir))
        self.assertEqual(os.listdir(self.home), [], "no key, folder or other file is created under HOME")

    def test_unsealed_ledger_row_rejected(self):
        """R1-ca5-2 (G36, DR-S2-1): under the flag as shipped in `claim_schema.json` the writers seal every row, and a row with no seal that a
        forger adds behind them (chain recomputed, anchor rewritten without the key) is a `seal_missing` problem, never a clean ledger."""
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
            S.schema()["integrity"]["seal"] = json.load(f)["integrity"]["seal"]
        rows, probs = self.build(3)
        self.assertEqual((probs, [bool(r.get("s")) for r in rows]), ([], [True] * 3), "the shipped schema must seal what the writers write")
        forged = self.raw()
        forged.append({"v": 2, "seq": 4, "ts": 1.0, "at": 1.0, "kind": "hook_gap", "claim_id": None, "owner": None,
                       "data": {"kind": "field_unreadable", "what": "forged"}, "prev": forged[-1]["h"]})
        self.rechain(forged)
        self.put(forged, self.unkeyed_anchor(forged))
        got = self.verify()
        self.assertTrue(any(p.startswith("seal_missing:seq4") for p in got), got)

    def test_the_funnel_integrity_audit_is_clean_on_a_sealed_ledger_and_writes_nothing(self):
        # The funnel audit reads one key for every session (`L.key_path()`, not yet per session: an open item for the funnel's owner), so this
        # test seals under the per-run key file, the one key every session shares (the same code path, a different file).
        os.environ[L.KEY_FILE_ENV] = os.path.join(self.home, "run", "seal.key")
        self.addCleanup(os.environ.pop, L.KEY_FILE_ENV, None)
        self.build(6)
        before = _tree(self.root, self.home)
        sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
        import claim_funnel as CF
        res = CF.integrity(self.root, subagents_dir=os.path.join(self.home, "none"))
        self.assertEqual((res["problems"], res["seals"], res["chain"]), (0, {}, {}))
        self.assertEqual(res["seal"], {"enabled": True, "key_available": True, "sealed_sessions": 1, "status": "verified"})
        self.assertEqual(_tree(self.root, self.home), before)


def _tree(*roots):
    out = {}
    for root in roots:
        for d, _dirs, files in os.walk(root):
            for f in files:
                p = os.path.join(d, f)
                with open(p, "rb") as fh:
                    out[p] = fh.read()
    return out


class TestFlagOff(SealCase):
    seal = False

    def test_flag_off_writes_no_seal_no_key_and_a_two_field_anchor(self):
        rows, probs = self.build(6)
        self.assertEqual(probs, [])
        self.assertTrue(all("s" not in r for r in rows))
        self.assertFalse(os.path.exists(L.session_key_dir()))
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".claim-audit")))
        self.assertEqual(sorted(L.read_anchor(self.root, self.session)), ["h", "seq"])
        self.assertEqual(self.verify(), [])

    def test_flag_off_the_environment_does_not_switch_the_seal_on(self):
        for k, v in (("CLAIM_GATE_SEAL", "1"), ("CLAIM_SEAL", "true"), ("INTEGRITY_SEAL", "1"), ("CLAIM_GATE_PROVE", "main:Write")):
            os.environ[k] = v
            self.addCleanup(os.environ.pop, k, None)
        rows, _p = self.build(3)
        self.assertTrue(all("s" not in r for r in rows))
        self.assertFalse(os.path.exists(L.session_key_dir()))

    def test_only_the_boolean_true_switches_the_seal_on(self):
        for v in ("true", 1, "1", "yes", [True], None, 0):
            S.schema()["integrity"]["seal"] = v
            L.append(self.root, "sx", "hook_gap", None, None, {"kind": "field_unreadable", "what": "x"}, at=1.0)
        rows, _p = self.read("sx")
        self.assertTrue(all("s" not in r for r in rows))
        self.assertFalse(os.path.exists(L.session_key_dir()))


# ---- unsealed prefix -----------------------------------------------------------------------------------------------------------
class TestPrefix(SealCase):
    def test_an_unsealed_prefix_is_tolerated_and_the_anchor_names_where_sealing_began(self):
        S.schema()["integrity"]["seal"] = False
        self.build(3)
        S.schema()["integrity"]["seal"] = True
        rows, probs = self.build(4, start=3)
        self.assertEqual(probs, [])
        self.assertEqual([("s" in r) for r in rows], [False] * 3 + [True] * 4)
        self.assertEqual(self.verify(), [])
        self.assertEqual(L.read_anchor(self.root, self.session)["sf"], 4)

    def test_an_unsealed_row_after_a_sealed_one_is_seal_missing(self):
        self.build(4)
        S.schema()["integrity"]["seal"] = False
        self.build(1, start=4)
        probs = self.verify()
        self.assertTrue(any(p.startswith("seal_missing:seq5") for p in probs), probs)

    def test_a_ledger_that_began_before_the_flag_stays_unsealed_and_clean_until_the_first_sealed_write(self):
        S.schema()["integrity"]["seal"] = False
        self.build(5)
        self.assertEqual(self.verify(), [])
        self.assertFalse(os.path.exists(L.session_key_dir()))

    def test_sealed_from_survives_a_crash_between_the_first_sealed_row_and_its_anchor(self):
        S.schema()["integrity"]["seal"] = False
        self.build(2)
        S.schema()["integrity"]["seal"] = True
        self.build(1, start=2)
        os.remove(self.apath())                             # the anchor of the first sealed write was never written
        self.build(2, start=3)
        self.assertEqual((self.verify(), L.read_anchor(self.root, self.session)["sf"]), ([], 3))

    def test_a_forged_anchor_does_not_make_the_writer_sign_a_forged_sealed_from(self):
        self.build(3)
        self.put(self.raw(), {"seq": 3, "h": "x", "sf": 99, "ah": "0" * 64})
        self.build(2, start=3)
        self.assertEqual((self.verify(), L.read_anchor(self.root, self.session)["sf"]), ([], 1))

    def test_the_key_unavailable_at_write_time_writes_unsealed_rows_and_the_audit_says_so(self):
        with open(os.path.join(self.root, ".laiath", ".claim-audit"), "w") as f:         # a file where the key folder belongs: no key can be created
            f.write("x")
        rows, probs = self.build(3)
        gaps = [r for r in rows if r["kind"] == "hook_gap" and r["data"].get("kind") == "seal_key_missing"]
        self.assertEqual((probs, [("s" in r) for r in rows], len(gaps)), ([], [False] * 4, 1))          # P4: one mirrored `hook_gap(seal_key_missing)`, never a block
        self.assertEqual(self.verify(), [])
        sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
        import claim_funnel as CF
        res = CF.integrity(self.root, subagents_dir=os.path.join(self.home, "none"))
        self.assertEqual(res["seal"], {"enabled": True, "key_available": False, "sealed_sessions": 0, "status": "unverifiable"})

    def test_a_sealed_ledger_whose_key_is_gone_is_seal_key_unavailable(self):
        self.build(3)
        os.remove(L.key_path(session=self.session))
        self.assertEqual(self.verify(), ["seal_key_unavailable"])
        rows, _p = self.read()
        self.assertEqual(L.verify_seals(rows, None, None), ["seal_key_unavailable"])


# ---- the mutation matrix --------------------------------------------------------------------------------------------------------
N = 6


def _flip(rows, i):
    rows[i]["data"] = dict(rows[i]["data"], what=rows[i]["data"]["what"] + "!")


class TestMutations(SealCase):
    """Every mutation of the matrix, at every position it has, must give at least one seal problem. The forger knows the chain algorithm
    (it recomputes `prev` and `h` after the edit) and not the key."""

    def setUp(self):
        super().setUp()
        self.build(N)
        self.clean_rows = self.raw()
        self.clean_anchor = L.read_anchor(self.root, self.session)
        self.seen = set()

    def check(self, rows, anchor, name, key=None):
        self.put(rows, anchor)
        got = L.verify_seals(self.read()[0], self.key() if key is None else key, L.read_anchor(self.root, self.session))
        self.assertTrue(got, name)
        for p in got:
            self.assertRegex(p, PROBLEM)
            self.seen.add(p.split(":")[0])
        return got

    def fresh(self):
        return [dict(r, data=dict(r["data"])) for r in self.clean_rows], dict(self.clean_anchor)

    def test_a_clean_ledger_has_no_problem(self):
        self.put(*self.fresh())
        self.assertEqual(self.verify(), [])

    def test_flipped_value_in_every_row_even_with_the_chain_recomputed(self):
        for i in range(N):
            rows, a = self.fresh()
            _flip(rows, i)
            self.check(self.rechain(rows), a, "flip %d" % i)
        for i in range(N):                                   # chain left broken
            rows, a = self.fresh()
            _flip(rows, i)
            self.check(rows, a, "flip raw %d" % i)

    def test_flipped_bit_of_the_seal_itself(self):
        for i in range(N):
            for pos in (0, 31, 63):
                rows, a = self.fresh()
                s = rows[i]["s"]
                rows[i]["s"] = s[:pos] + ("0" if s[pos] != "0" else "1") + s[pos + 1:]
                got = self.check(self.rechain(rows), a, "seal bit %d/%d" % (i, pos))
                self.assertIn("seal_mismatch:seq%d" % (i + 1), got)

    def test_deleted_row_anywhere(self):
        for i in range(N):
            rows, a = self.fresh()
            del rows[i]
            self.check(self.rechain(rows), a, "delete %d" % i)
            rows, a = self.fresh()
            del rows[i]
            for k, r in enumerate(rows):                     # the forger also renumbers the sequence
                r["seq"] = k + 1
            self.check(self.rechain(rows), a, "delete+renumber %d" % i)
            rows, a = self.fresh()
            del rows[i]
            for k, r in enumerate(rows):
                r["seq"] = k + 1
            rows = self.rechain(rows)
            self.check(rows, self.unkeyed_anchor(rows), "delete+renumber+unkeyed anchor %d" % i)

    def test_reordered_pair(self):
        for i in range(N - 1):
            rows, a = self.fresh()
            rows[i], rows[i + 1] = rows[i + 1], rows[i]
            self.check(self.rechain(rows), a, "swap %d" % i)
            rows, a = self.fresh()
            rows[i], rows[i + 1] = rows[i + 1], rows[i]
            for k, r in enumerate(rows):
                r["seq"] = k + 1
            self.check(self.rechain(rows), a, "swap+renumber %d" % i)

    def test_truncated_tail_with_the_old_anchor_with_an_unkeyed_anchor_and_with_none(self):
        for keep in range(0, N):
            rows, a = self.fresh()
            rows = rows[:keep]
            got = self.check(rows, a, "truncate old anchor %d" % keep)
            self.assertIn("seal_anchor_mismatch", got)
            rows, a = self.fresh()
            rows = rows[:keep]
            self.check(rows, self.unkeyed_anchor(rows), "truncate unkeyed anchor %d" % keep) if rows else None
            rows, a = self.fresh()
            rows = rows[:keep]
            if rows:
                self.check(rows, None, "truncate no anchor %d" % keep)

    def test_forged_row_appended_without_the_key(self):
        for forged_s in (None, "0" * 64, "f" * 64, "x", 5):
            rows, a = self.fresh()
            extra = {"v": 2, "seq": N + 1, "ts": 1.0, "at": 1.0, "kind": "hook_gap", "claim_id": None, "owner": None,
                     "data": {"kind": "field_unreadable", "what": "forged"}, "prev": rows[-1]["h"]}
            if forged_s is not None:
                extra["s"] = forged_s
            rows.append(extra)
            self.rechain(rows)
            self.check(rows, self.unkeyed_anchor(rows), "forged tail %r" % (forged_s,))
            rows2 = [dict(r) for r in rows]
            self.check(rows2, a, "forged tail old anchor %r" % (forged_s,))

    def test_forged_chain_without_the_key_replaces_every_row(self):
        rows = []
        for i in range(N):
            rows.append({"v": 2, "seq": i + 1, "ts": 1.0, "at": 1.0, "kind": "hook_gap", "claim_id": None, "owner": None,
                         "data": {"kind": "field_unreadable", "what": "f%d" % i}, "prev": "", "s": "0" * 64})
        self.rechain(rows)
        got = self.check(rows, dict(self.clean_anchor), "forged chain, old anchor")
        self.assertIn("seal_anchor_mismatch", got)
        self.check([dict(r) for r in rows], self.unkeyed_anchor(rows), "forged chain, forged seals, unkeyed anchor")

    def test_sealed_then_stripped_ledger_with_the_keyed_anchor_kept(self):
        rows, a = self.fresh()
        for r in rows:
            del r["s"]
        got = self.check(self.rechain(rows), a, "stripped, keyed anchor")
        self.assertTrue(any(p.startswith("seal_missing") for p in got))
        self.assertIn("seal_anchor_mismatch", got)           # the tail hash changed with the removal of the seals

    def test_sealed_then_stripped_prefix_is_seal_missing_at_the_boundary_of_the_anchor(self):
        for k in range(1, N):
            rows, a = self.fresh()
            for r in rows[:k]:
                del r["s"]
            got = self.check(self.rechain(rows), a, "strip first %d" % k)
            self.assertTrue(all(("seal_missing:seq%d" % (i + 1)) in got for i in range(k)), got)
            rows, a = self.fresh()
            for r in rows[:k]:
                del r["s"]
            rows = self.rechain(rows)
            self.check(rows, self.unkeyed_anchor(rows), "strip first %d, unkeyed anchor" % k)

    def test_replaced_anchor(self):
        rows, a = self.fresh()
        for repl in (None, {}, {"seq": N, "h": rows[-1]["h"]}, dict(a, ah="0" * 64), dict(a, ah=5), dict(a, ah=None), dict(a, sf=a["sf"] + 1),
                     dict(a, sf=0), dict(a, sf=True), dict(a, sf="1"), dict(a, seq=N - 1), dict(a, h="0" * 64), dict(a, seq=True), dict(a, seq=10 ** 400),
                     dict(a, sf=10 ** 400), {"seq": N, "h": rows[-1]["h"], "sf": 1}, {"seq": N, "h": rows[-1]["h"], "ah": a["ah"]}, [1, 2], "x", 5):
            if repl is None or isinstance(repl, (dict, list, str, int)):
                self.put(rows, repl if isinstance(repl, dict) else (None if repl is None else "keep"))
                if isinstance(repl, (list, str, int)):
                    with open(self.apath(), "w", encoding="utf-8") as f:
                        f.write(json.dumps(repl))
                got = L.verify_seals(self.read()[0], self.key(), L.read_anchor(self.root, self.session))
                self.assertIn("seal_anchor_mismatch", got, repl)
                self.seen.add("seal_anchor_mismatch")

    def test_key_swap(self):
        other = os.urandom(32)
        self.put(*self.fresh())
        rows, _p = self.read()
        got = L.verify_seals(rows, other, L.read_anchor(self.root, self.session))
        self.assertEqual(sorted(g for g in got if g.startswith("seal_mismatch")), sorted("seal_mismatch:seq%d" % (i + 1) for i in range(N)))
        self.assertIn("seal_anchor_mismatch", got)

    def test_moved_sealed_from_in_the_anchor_needs_the_key(self):
        rows, a = self.fresh()
        for sf in (0, 2, N, N + 1, -1):
            got = self.check([dict(r) for r in rows], dict(a, sf=sf), "sf %d" % sf)
            self.assertIn("seal_anchor_mismatch", got)

    def test_sealed_from_moved_forward_by_stripping_and_retagging_is_not_possible_without_the_key(self):
        rows, a = self.fresh()
        for r in rows[:2]:
            del r["s"]
        rows = self.rechain(rows)
        key = self.key()
        a2 = dict(self.unkeyed_anchor(rows), sf=3, ah=hmac.new(os.urandom(32), ("%d|%s|3" % (N, rows[-1]["h"])).encode(), hashlib.sha256).hexdigest())
        self.check(rows, a2, "boundary moved, forged tag")
        self.assertEqual(key, self.key())

    def test_the_seal_names_verify_seals_writes_are_the_schema_list(self):
        seen = set()
        rows, a = self.fresh()
        _flip(rows, 2)
        seen |= {g.split(":")[0] for g in self.check(self.rechain(rows), a, "flip")}
        rows, a = self.fresh()
        del rows[-1]["s"]
        seen |= {g.split(":")[0] for g in self.check(self.rechain(rows), a, "strip")}
        rows, a = self.fresh()
        seen |= {g.split(":")[0] for g in self.check(rows[:3], a, "truncate")}
        self.put(*self.fresh())
        seen |= {g.split(":")[0] for g in L.verify_seals(self.read()[0], None, None)}
        self.assertEqual(sorted(seen), sorted(S.schema()["seal_problems"]))
        self.assertEqual(len(S.schema()["seal_problems"]), 4)

    def test_random_pairs_of_mutations_are_detected(self):
        rng = random.Random(61)
        ops = []

        def flip(rows, a):
            _flip(rows, rng.randrange(len(rows)))

        def delete(rows, a):
            if len(rows) > 1:
                del rows[rng.randrange(len(rows))]

        def swap(rows, a):
            if len(rows) > 1:
                i = rng.randrange(len(rows) - 1)
                rows[i], rows[i + 1] = rows[i + 1], rows[i]

        def truncate(rows, a):
            del rows[rng.randrange(1, len(rows)):]

        def strip(rows, a):
            rows[rng.randrange(len(rows))].pop("s", None)

        def reseal(rows, a):
            rows[rng.randrange(len(rows))]["s"] = os.urandom(32).hex()

        def anchor(rows, a):
            a["sf"] = rng.randrange(0, 9)

        ops = [flip, delete, swap, truncate, strip, reseal, anchor]
        for n in range(300):
            rows, a = self.fresh()
            for op in rng.sample(ops, 2):
                op(rows, a)
            if rows == self.clean_rows and a == self.clean_anchor:
                continue
            rows = self.rechain(rows) if rng.random() < 0.7 else rows
            self.put(rows, a if rng.random() < 0.7 else (self.unkeyed_anchor(rows) if rows else None))
            got = self.read()[1] + self.verify()          # a reorder or a deletion without a recomputed chain is `read_rows`' to find; with one, the seals are
            clean_again = rows == self.clean_rows and L.read_anchor(self.root, self.session) == self.clean_anchor
            self.assertTrue(got or clean_again, "round %d undetected" % n)

    def test_residual_a_wholly_stripped_ledger_with_an_unkeyed_anchor_reads_as_pre_activation(self):
        """The one accepted residual of the plan: with every seal removed and the anchor replaced by an unkeyed one, nothing says the ledger was ever sealed."""
        rows, _a = self.fresh()
        for r in rows:
            del r["s"]
        rows = self.rechain(rows)
        self.put(rows, self.unkeyed_anchor(rows))
        self.assertEqual(self.verify(), [])


class TestSealedFoldEquality(SealCase):
    def replay(self, rows, seal):
        """The rows through the real writers into a fresh ledger (flag `seal`); every second one by `append`, a run of three by one `transact`."""
        S.schema()["integrity"]["seal"] = seal
        session = "sealed" if seal else "plain"
        if seal:
            self.provision(session)
        i = 0
        while i < len(rows):
            if i % 2 == 0 and i + 2 < len(rows):
                batch = [(r["kind"], r["claim_id"], r["owner"], r["data"], r["at"]) for r in rows[i:i + 3]]
                L.transact(self.root, session, lambda rs, f, batch=batch: (None, batch))
                i += 3
            else:
                r = rows[i]
                L.append(self.root, session, r["kind"], r["claim_id"], r["owner"], r["data"], at=r["at"])
                i += 1
        return self.read(session)

    def test_the_fold_of_a_sealed_ledger_equals_the_fold_of_an_unsealed_one_for_every_step_of_random_traces(self):
        for seed in range(12):
            d, ts = D.random_trace(random.Random(seed), 60)
            sealed_rows, p1 = self.replay(d.rows, True)
            plain_rows, p2 = self.replay(d.rows, False)
            self.assertEqual((p1, p2), ([], []))
            self.assertTrue(all("s" in r for r in sealed_rows) and not any("s" in r for r in plain_rows))
            for k in range(1, len(d.rows) + 1, 3):
                at = d.rows[k - 1]["at"] + 1
                a, b = F.fold(sealed_rows[:k], at), F.fold(plain_rows[:k], at)
                self.assertEqual((D.snapshot_fold(a), a.rounds_by_owner, a.problems), (D.snapshot_fold(b), b.rounds_by_owner, b.problems), "seed %d step %d" % (seed, k))
                self.assertEqual(F.c2_state(sealed_rows[:k]), F.c2_state(plain_rows[:k]))
            self.assertEqual(D.dossier_digest_fold(F.fold(sealed_rows, ts)), D.dossier_digest_fold(F.fold(plain_rows, ts)))
            self.assertEqual(L.verify_seals(sealed_rows, self.key("sealed"), L.read_anchor(self.root, "sealed")), [])
            S.schema()["integrity"]["seal"] = True

    def test_the_fold_equality_holds_over_every_row_kind_of_the_schema(self):
        rows = []
        for kind, fields in sorted(S.schema()["event_data"].items()):
            data = {f: ("c1" if f in ("claim", "supersedes") else 1 if f in ("round", "revision", "seq") else "x") for f in fields}
            rows.append({"kind": kind, "claim_id": "c1", "owner": "s:a", "data": data, "at": 1000.0 + len(rows)})
        sealed_rows, p1 = self.replay(rows, True)
        plain_rows, p2 = self.replay(rows, False)
        self.assertEqual((p1, p2), ([], []))
        self.assertEqual([r["kind"] for r in sealed_rows], [r["kind"] for r in plain_rows])       # the fold's own problems are mirrored as `hook_gap` rows, the same in both
        self.assertGreaterEqual(len(sealed_rows), len(rows))
        kinds = {r["kind"] for r in sealed_rows}
        for must in ("reconciled", "child_launched", "hook_gap", "guard_denied", "reviewer_launched", "hold_opened_author", "supplement_injected"):
            self.assertIn(must, kinds)
        for at in (1000.0, 1500.0, 1e6):
            a, b = F.fold(sealed_rows, at), F.fold(plain_rows, at)
            self.assertEqual((D.snapshot_fold(a), a.problems, a.ledger_problems if hasattr(a, "ledger_problems") else None),
                             (D.snapshot_fold(b), b.problems, b.ledger_problems if hasattr(b, "ledger_problems") else None))
        self.assertEqual(L.verify_seals(sealed_rows, self.key("sealed"), L.read_anchor(self.root, "sealed")), [])


# ---- the key file ---------------------------------------------------------------------------------------------------------------
class TestKeyFile(SealCase):
    def kp(self):
        return os.path.join(self.root, ".laiath", ".claim-audit", "seal.key")

    def test_load_without_create_never_writes(self):
        self.assertIsNone(L.load_key(self.kp(), create=False))
        self.assertFalse(os.path.exists(os.path.dirname(self.kp())))

    def test_create_then_load_gives_the_same_key(self):
        k = L.load_key(self.kp(), create=True)
        self.assertEqual((len(k), L.load_key(self.kp(), create=False), L.load_key(self.kp(), create=True)), (32, k, k))

    def test_a_key_with_newline_cr_and_ctrl_z_bytes_reads_back_whole(self):
        # Windows text mode would end the read at 0x1A and fold CRLF: the key is read in binary mode (t68).
        os.makedirs(os.path.dirname(self.kp()))
        blob = (b"\x0a\x0d\x1a\x00" * 8)
        with open(self.kp(), "wb") as f:
            f.write(blob)
        self.assertEqual(L.load_key(self.kp(), create=False), blob)

    def test_concurrent_creators_all_get_one_key(self):
        out = []

        def go():
            out.append(L.load_key(self.kp(), create=True))
        ts = [threading.Thread(target=go) for _ in range(16)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(set(out)), 1)
        self.assertIsNotNone(out[0])
        self.assertEqual(os.listdir(os.path.dirname(self.kp())), ["seal.key"])

    def test_concurrent_processes_get_one_key(self):
        code = ("import sys; sys.path.insert(0, %r); import _claim_ledger as L; k = L.load_key(%r, create=True); print(k.hex() if k else 'NONE')"
                % (HOOKS_DIR, self.kp()))
        ps = [subprocess.Popen([sys.executable, "-I", "-B", "-c", code], stdout=subprocess.PIPE) for _ in range(8)]
        outs = {p.communicate()[0].decode().strip() for p in ps}
        self.assertEqual(len(outs), 1)
        self.assertNotIn("NONE", outs)

    def test_a_file_that_is_not_exactly_32_bytes_is_no_key_and_is_never_replaced(self):
        os.makedirs(os.path.dirname(self.kp()))
        for blob in (b"", b"x" * 31, b"x" * 33, b"x" * 100000):
            with open(self.kp(), "wb") as f:
                f.write(blob)
            self.assertIsNone(L.load_key(self.kp(), create=False))
            self.assertIsNone(L.load_key(self.kp(), create=True))
            with open(self.kp(), "rb") as f:
                self.assertEqual(f.read(), blob)

    def test_a_directory_a_fifo_and_a_dangling_link_are_no_key_and_nothing_blocks(self):
        os.makedirs(os.path.dirname(self.kp()))
        os.mkdir(self.kp())
        self.assertIsNone(L.load_key(self.kp(), create=True))
        os.rmdir(self.kp())
        os.mkfifo(self.kp())
        done = []
        t = threading.Thread(target=lambda: done.append(L.load_key(self.kp(), create=True)), daemon=True)
        t.start()
        t.join(5)
        self.assertEqual(done, [None], "a FIFO in the key place must not be opened")
        os.remove(self.kp())
        os.symlink(os.path.join(self.home, "nowhere"), self.kp())
        self.assertIsNone(L.load_key(self.kp(), create=True))
        self.assertTrue(os.path.islink(self.kp()))

    def test_a_file_where_the_key_directory_should_be_gives_none(self):
        with open(os.path.dirname(self.kp()), "w") as f:
            f.write("x")
        self.assertIsNone(L.load_key(self.kp(), create=True))

    def test_hostile_paths_give_none(self):
        for p in (None, "", 5, ["a"], "a\0b", "x" * 5000, "/proc/self/mem", "/dev/null", "/nonexistent/dir/seal.key"):
            self.assertIsNone(L.load_key(p, create=False), p)

    def test_key_path_reads_the_project_root_never_the_home_of_the_environment(self):
        want = os.path.join(self.root, ".laiath", ".claim-audit", "seal.key")
        self.assertEqual(L.key_path({"HOME": "/h"}, root=self.root), want)
        self.assertEqual(L.key_path({"HOME": "/h", "CLAUDE_PROJECT_DIR": self.root}), want)
        self.assertEqual(L.key_path({}), want)                                           # CLAUDE_PROJECT_DIR of the process names this test's root
        self.assertEqual(L.key_path({"HOME": "/h"}, session="s9", root=self.root), os.path.join(os.path.dirname(want), "sessions", "s9.key"))
        self.assertEqual(L.session_key_dir({"HOME": "/h"}, root=self.root), os.path.join(os.path.dirname(want), "sessions"))

    def test_no_project_root_with_a_laiath_folder_gives_no_key_path_and_creates_nothing(self):
        bare = os.path.join(os.path.dirname(self.root), "bare")
        os.makedirs(bare)
        self.assertIsNone(L.key_path({"HOME": self.home}, root=bare))
        self.assertIsNone(L.key_path({"HOME": self.home}, session="s1", root=bare))
        self.assertIsNone(L.session_key_dir({"HOME": self.home}, root=bare))
        self.assertIsNone(L.failopen_counter_path("s1", bare, {"HOME": self.home}))
        self.assertEqual(os.listdir(bare), [])
        self.assertEqual(os.listdir(self.home), [], "no fallback to HOME")
        self.assertTrue(L.guarded_key_path({"HOME": self.home}, bare).startswith(bare + os.sep), "the guard still names the default folder")

    def test_key_path_honours_the_schema_value_forms(self):
        old = S.schema()["integrity"]["key_path"]
        try:
            for v in (None, "", 5, []):
                S.schema()["integrity"]["key_path"] = v
                self.assertIsNone(L.key_path({"HOME": "/h"}, root=self.root))
            S.schema()["integrity"]["key_path"] = "/abs/seal.key"
            self.assertEqual(L.key_path({"HOME": "/h"}), "/abs/seal.key")
            S.schema()["integrity"]["key_path"] = "~/k"
            self.assertEqual(L.key_path({"HOME": "/h"}), "/h/k")
            self.assertEqual(L.key_path({"HOME": 5}), os.path.expanduser("~/k"))
        finally:
            S.schema()["integrity"]["key_path"] = old

    def test_the_env_override_still_wins_over_the_project_folder(self):
        run = os.path.join(self.home, "run", "seal.key")
        self.assertEqual(L.key_path({L.KEY_FILE_ENV: run}, root=self.root), run)
        self.assertEqual(L.key_path({L.KEY_FILE_ENV: run}, session="s1", root=self.root), run)


# ---- hostile input --------------------------------------------------------------------------------------------------------------
HUGE = 10 ** 400


class TestHostile(SealCase):
    def test_verify_seals_is_total_over_forged_rows_anchors_and_keys(self):
        key = os.urandom(32)
        vals = [None, True, False, 0, 1, -1, 2 ** 63, HUGE, -HUGE, 1.5, float("nan"), float("inf"), "", "x", "0" * 64, "é" * 40, "\ud800", [], [1], {}, {"a": 1}]
        rng = random.Random(5)
        for _ in range(3000):
            rows = []
            for _i in range(rng.randrange(0, 5)):
                r = rng.choice([{}, {"seq": 1}, dict(seq=rng.choice(vals), s=rng.choice(vals), h=rng.choice(vals), prev=rng.choice(vals), kind=rng.choice(vals),
                                                     data=rng.choice(vals)), "row", None, 5, [1]])
                rows.append(r)
            anchor = rng.choice([None, 5, "x", [], {}, {"seq": rng.choice(vals), "h": rng.choice(vals), "sf": rng.choice(vals), "ah": rng.choice(vals)}])
            for k in (key, None):
                got = L.verify_seals(rows, k, anchor)
                self.assertIsInstance(got, list)
                for p in got:
                    self.assertRegex(p, PROBLEM)
        for bad in (None, 5, "x", {"a": 1}):
            self.assertEqual(L.verify_seals(bad, key, None), [])

    def test_verify_seals_names_at_most_the_cap_of_rows_per_head(self):
        rows = [{"seq": i + 1, "s": "0" * 64, "h": "h", "prev": "p", "kind": "k", "data": {}} for i in range(100)]
        got = L.verify_seals(rows, os.urandom(32), None)
        self.assertEqual(len([g for g in got if g.startswith("seal_mismatch")]), L.SEAL_PROBLEM_CAP)
        rows = [{"seq": i + 1, "h": "h"} for i in range(100)]
        rows[0]["s"] = "0" * 64
        got = L.verify_seals(rows, os.urandom(32), None)
        self.assertEqual(len([g for g in got if g.startswith("seal_missing")]), L.SEAL_PROBLEM_CAP)

    def test_a_row_with_a_forged_seq_is_named_with_a_question_mark_and_a_huge_one_does_not_blow_up(self):
        key = os.urandom(32)
        got = L.verify_seals([{"seq": HUGE, "s": "0" * 64}, {"seq": True, "s": "0" * 64}, {"seq": "1", "s": 5}, {"seq": 2 ** 62, "s": "x"}], key, None)
        self.assertEqual([g for g in got if g.startswith("seal_mismatch")], ["seal_mismatch:seq?"] * 4)

    def test_the_seal_compare_is_constant_time_and_total_over_non_ascii_text(self):
        key = os.urandom(32)
        for s in ("é" * 64, "\ud800" * 64, "0" * 63 + "é", b"x", 5):
            got = L.verify_seals([{"seq": 1, "s": s, "h": "h", "prev": "p", "kind": "k", "data": {}}], key, None)
            self.assertIn("seal_mismatch:seq1", got)
        self.assertTrue(L._same("a" * 64, "a" * 64))
        self.assertFalse(L._same("a" * 64, "a" * 63 + "b"))
        self.assertFalse(L._same("a", None))
        self.assertFalse(L._same(b"a", "a"))

    def test_read_anchor_is_total(self):
        self.build(2)
        for blob in (b"", b"\xff\xfe", b"{", b"[]", b'"x"', b"5", b"null", b"{" * 100000, b"[" * 100000, b'{"seq": ' + b"9" * 100000 + b"}"):
            with open(self.apath(), "wb") as f:
                f.write(blob)
            a = L.read_anchor(self.root, self.session)
            self.assertTrue(a is None or isinstance(a, dict))
        os.remove(self.apath())
        self.assertIsNone(L.read_anchor(self.root, self.session))
        os.mkdir(self.apath())
        self.assertIsNone(L.read_anchor(self.root, self.session))
        self.assertIsNone(L.read_anchor(self.root, None))

    def test_writing_through_a_ledger_whose_anchor_is_garbage_still_seals_and_heals_the_anchor(self):
        self.build(3)
        with open(self.apath(), "wb") as f:
            f.write(b"\xff{")
        self.build(1, start=3)
        self.assertEqual(self.verify(), [])


# ---- fix pass 1 (R1-C-3, R0-F-1): known-answer vectors computed outside the library, a forged surrogate is a mismatch -------------
class TestKnownAnswers(unittest.TestCase):
    """Vectors computed with `hmac` directly (never with `L._tag` or `L._seal_hex`, which they pin)."""

    KEY = bytes(range(32))
    H = "ab" * 32

    def test_the_anchor_tag_known_vectors(self):
        self.assertEqual(L._tag(self.KEY, 7, self.H, 1), "ce1866fcbd473e612909af107f1d9f234b61273dd88c09a3f621c29e9b311d72")
        self.assertEqual(L._tag(self.KEY, 0, "00" * 32, 0), "751a2c54f14747a1bfa472ec7e46396f3f56a06ff5036936c833191700a1862d")
        self.assertEqual(L._tag(self.KEY, 7, self.H, 2), "c77a1e57eb056bd3c82e20d182b4a5a8d094488b94e49a172c43308206799ad2")
        self.assertEqual(L._tag(self.KEY, 8, self.H, 1), "9b8839ac982e6c9625792e601ae6aaa8a29d8b81ed3486c293912cbc114dc636")
        self.assertNotEqual(L._tag(bytes(range(1, 33)), 7, self.H, 1), L._tag(self.KEY, 7, self.H, 1))

    def test_the_row_seal_known_vector_covers_the_body_without_s_and_h(self):
        row = {"at": 1.5, "claim_id": None, "data": {"a": 1}, "kind": "x", "owner": "o", "prev": "f" * 64, "seq": 3}
        want = "4b0cc02cdbe2cee6927ffa736bfb321fd10e98467d8499a9e18719ce59ff8811"
        self.assertEqual(L._seal_hex(self.KEY, row), want)
        self.assertEqual(L._seal_hex(self.KEY, dict(row, s="old", h="x" * 64)), want)
        self.assertEqual(L.seal_row(self.KEY, row), dict(row, s=want))

    def test_a_lone_surrogate_in_a_forged_anchor_is_a_mismatch_not_an_exception(self):
        self.assertEqual(L._tag(self.KEY, 1, "\ud800", 1), "54dfc6b245a2d401d781915b1c8348a31857526f82ef09edb3cb9c8d5607337c")
        prev, rows = L.ZERO, []
        for seq in (1, 2):
            r = L.seal_row(self.KEY, {"seq": seq, "prev": prev, "kind": "x", "claim_id": None, "owner": "o", "data": {}, "at": 1.0})
            r["h"] = L._hash(prev, r)
            prev = r["h"]
            rows.append(r)
        good = {"seq": 2, "h": rows[-1]["h"], "sf": 1, "ah": L._tag(self.KEY, 2, rows[-1]["h"], 1)}
        self.assertEqual(L.verify_seals(rows, self.KEY, good), [])
        for forged in ({"seq": 2, "h": "\ud800", "sf": 1, "ah": "x"}, {"seq": 2, "h": "\ud800", "sf": 1, "ah": "\ud800"}, dict(good, h="\udfff" * 3)):
            self.assertEqual(L.verify_seals(rows, self.KEY, forged), ["seal_anchor_mismatch"])


if __name__ == "__main__":
    unittest.main()
