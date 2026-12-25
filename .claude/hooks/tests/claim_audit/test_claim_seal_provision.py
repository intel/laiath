#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Seal key auto-provision (plan P4, UD-8): the SessionStart hook `claim-seal-key-provision.py` mints one key per conversation session
(`<project root>/.laiath/.claim-audit/sessions/<session id>.key`) on `startup` and `clear` and only reuses it on `resume` and `compact`; the ledger writers
never create a key; the per-run key file (`CLAIM_AUDIT_SEAL_KEY_FILE`) wins in every form; the never-block rule for a missing, short or unreadable
key (`hook_gap(seal_key_missing)` once, stderr line, `seal: unverifiable`); the guard that denies an agent write to a key; the seal flag is on in
the shipped schema; and a seal-on replay of a pre-activation ledger. Every test uses a temporary project root and HOME: the real key is never touched.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_seal_provision.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_seal_provision.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import _claim_fold as F  # noqa: E402
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
import claim_funnel as CF  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-seal-key-provision.py")
FUNNEL = os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py")


class Case(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = os.path.realpath(self._td.name)
        self.root, self.home = os.path.join(base, "proj"), os.path.join(base, "home")
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(self.home)
        self.keydir = os.path.join(self.root, ".laiath", ".claim-audit", "sessions")
        self.key = os.path.join(self.keydir, "s1.key")                                  # the key of session s1 (UD-8)
        self.runkey = os.path.join(base, "run", "seal.key")                             # a per-run key file (CI, headless)
        old = {k: os.environ.get(k) for k in ("HOME", "CLAUDE_PROJECT_DIR", L.KEY_FILE_ENV)}
        old_flag = S.schema()["integrity"]["seal"]
        os.environ["HOME"] = self.home
        os.environ["CLAUDE_PROJECT_DIR"] = self.root                                    # the hook subprocess and the library read the project root from it
        os.environ.pop(L.KEY_FILE_ENV, None)

        def restore():
            S.schema()["integrity"]["seal"] = old_flag
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(restore)

    def env(self, **extra):
        e = {k: v for k, v in os.environ.items() if k != L.KEY_FILE_ENV}
        e["HOME"] = self.home
        e.update(extra)
        return e

    def start(self, source="startup", session="s1", **extra):
        payload = {"source": source}
        if session is not None:
            payload["session_id"] = session
        return subprocess.run([sys.executable, "-I", "-S", "-B", HOOK], input=json.dumps(payload).encode(), capture_output=True, env=self.env(**extra), timeout=30)

    def key_of(self, session):
        return os.path.join(self.keydir, session + ".key")

    def use_runkey(self):
        """The funnel integrity audit reads one key (`L.key_path()`); a test that runs it names the per-run key file for the process."""
        os.environ[L.KEY_FILE_ENV] = self.runkey

    def seal(self, on):
        S.schema()["integrity"]["seal"] = on

    def rows(self, session="s1"):
        return L.read_rows(self.root, session)[0]

    def gaps(self, session="s1"):
        return [r for r in self.rows(session) if r["kind"] == "hook_gap" and r["data"].get("kind") == "seal_key_missing"]

    def integrity(self):
        """The funnel integrity audit in process (the seal flag of a test is set in process: the shipped schema has it on); (exit code as the CLI gives it, report)."""
        out = CF.integrity(self.root)
        return (1 if out["problems"] else 0), out


class TestProvision(Case):
    def test_key_is_created_once_with_mode_0600(self):
        r = self.start()
        self.assertEqual((r.returncode, r.stdout), (0, b""), r.stderr)
        st = os.stat(self.key)
        self.assertEqual((stat.S_IMODE(st.st_mode), st.st_size), (0o600, 32))
        self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(self.key)).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(os.path.dirname(self.key))).st_mode), 0o700)
        with open(self.key, "rb") as f:
            self.assertEqual(len(f.read()), 32)

    def test_a_second_start_does_not_rewrite_the_key(self):
        self.start()
        with open(self.key, "rb") as f:
            first = f.read()
        before = os.stat(self.key)
        r = self.start()
        after = os.stat(self.key)
        self.assertEqual(r.returncode, 0)
        with open(self.key, "rb") as f:
            self.assertEqual(f.read(), first)
        self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))

    def test_per_run_key_file_is_provisioned_by_the_same_path_and_home_is_untouched(self):
        run_key = self.runkey
        r = self.start(**{L.KEY_FILE_ENV: run_key})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((stat.S_IMODE(os.stat(run_key).st_mode), os.path.getsize(run_key)), (0o600, 32))
        self.assertFalse(os.path.exists(self.key), "the home key is not created when a per-run key is named")
        os.environ[L.KEY_FILE_ENV] = run_key
        self.assertEqual(L.key_path(), run_key)
        self.assertEqual(len(L.load_key(L.key_path())), 32)

    def test_a_short_key_is_left_alone_and_the_hook_still_exits_zero(self):
        os.makedirs(os.path.dirname(self.key))
        with open(self.key, "wb") as f:
            f.write(b"short")
        r = self.start()
        self.assertEqual(r.returncode, 0)
        # HOOK-CHANGE-TRIAGE: verdict: HOOK-WRONG (SID-009 M1/R7: a SessionStart hook prints no stderr; the fault goes to the fault log), evidence claim-seal-key-provision.py:_fault.
        self.assertEqual(r.stderr, b"")
        with open(self.key, "rb") as f:
            self.assertEqual(f.read(), b"short")

    def test_an_unwritable_home_is_exit_zero_with_a_stderr_line(self):
        blocker = os.path.join(self.home, "blocker")
        with open(blocker, "w") as f:
            f.write("x")
        r = self.start(**{L.KEY_FILE_ENV: os.path.join(blocker, "sub", "seal.key")})        # a parent that is a file: nothing can be created
        self.assertEqual((r.returncode, r.stdout), (0, b""))
        # HOOK-CHANGE-TRIAGE: verdict: HOOK-WRONG (SID-009 M1/R7: a SessionStart hook prints no stderr; the fault goes to the fault log), evidence claim-seal-key-provision.py:_fault.
        self.assertEqual(r.stderr, b"")


class TestSessionKey(Case):
    def read(self, session):
        with open(self.key_of(session), "rb") as f:
            return f.read()

    def test_seal_key_created_on_startup(self):
        """UD-8 (G38): `startup` and `clear` (a new conversation) mint the key of the session named in the payload, and only that one."""
        for source, sid in (("startup", "sA"), ("clear", "sB")):
            r = self.start(source=source, session=sid)
            self.assertEqual((r.returncode, r.stdout), (0, b""), r.stderr)
            st = os.stat(self.key_of(sid))
            self.assertEqual((stat.S_IMODE(st.st_mode), st.st_size), (0o600, 32), source)
        self.assertEqual(sorted(os.listdir(self.keydir)), ["sA.key", "sB.key"])
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".claim-audit", "seal.key")), "no global key is minted")
        self.assertEqual(os.listdir(self.home), [], "nothing is created under HOME")

    def test_seal_key_reused_on_resume_compact(self):
        """UD-8 (G38): `resume` and `compact` reuse the key (same bytes, same file) and never create one, also for a session whose key is gone."""
        self.start(source="startup", session="sA")
        first, before = self.read("sA"), os.stat(self.key_of("sA"))
        for source in ("resume", "compact"):
            r = self.start(source=source, session="sA")
            self.assertEqual((r.returncode, r.stdout), (0, b""), r.stderr)
            after = os.stat(self.key_of("sA"))
            self.assertEqual((self.read("sA"), before.st_ino, before.st_mtime_ns), (first, after.st_ino, after.st_mtime_ns), source)
            r = self.start(source=source, session="sGone")
            self.assertEqual(r.returncode, 0)
            # HOOK-CHANGE-TRIAGE: verdict: HOOK-WRONG (SID-009 M1/R7: a SessionStart hook prints no stderr; the fault goes to the fault log), evidence claim-seal-key-provision.py:_fault.
            self.assertEqual(r.stderr, b"")
            self.assertFalse(os.path.exists(self.key_of("sGone")), "%s minted a key" % source)
        self.assertEqual(os.listdir(self.keydir), ["sA.key"])

    def gone_key_fault_rows(self, source, **extra):
        """Start `source` for a session whose key is gone, the hook-error log redirected to a temp file; returns `(result, claim-seal-key-provision rows)`."""
        log = os.path.join(os.path.dirname(self.root), "hook-errors.jsonl")
        r = self.start(source=source, session="sGone", **{"LAIATH_HOOK_ERROR_LOG": log}, **extra)
        rows = []
        if os.path.exists(log):
            with open(log, encoding="utf-8") as f:
                rows = [d for d in map(json.loads, f.read().splitlines()) if d.get("hook") == "claim-seal-key-provision"]
        self.assertFalse(os.path.exists(self.key_of("sGone")), "%s minted a key" % source)
        return r, rows

    # HOOK-CHANGE-TRIAGE hook-message-contract: fault row only when the seal can matter; failure was "91 RuntimeError rows on compact with mode off"; verdict: HOOK-WRONG; evidence: a compact with the mode off wrote a fault row for each missing key.
    def test_gone_key_on_resume_compact_writes_no_fault_when_mode_off(self):
        """With the claim-audit mode off (blank env value falls through to no mode file: the default), a missing key on `resume` and `compact`
        records no fault row (the 91-row symptom), mints nothing and prints nothing."""
        for source in ("resume", "compact"):
            r, rows = self.gone_key_fault_rows(source, LAIATH_CLAIM_AUDIT="")
            self.assertEqual((r.returncode, r.stdout, r.stderr), (0, b"", b""), source)
            self.assertEqual(rows, [], source)

    def test_gone_key_on_resume_compact_still_faults_when_mode_full(self):
        """Positive control: the same setup with the mode `full` records exactly one fault row, so the test above is not vacuous."""
        for source in ("resume", "compact"):
            r, rows = self.gone_key_fault_rows(source, LAIATH_CLAIM_AUDIT="full")
            self.assertEqual((r.returncode, r.stdout, r.stderr), (0, b"", b""), source)
            self.assertEqual(len(rows), 1, (source, rows))
            self.assertIn("never creates one", json.dumps(rows[0]), source)
            os.remove(os.path.join(os.path.dirname(self.root), "hook-errors.jsonl"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the mark above (fault row only when the seal can matter); failure was "91 RuntimeError rows on compact with mode off"; verdict: HOOK-WRONG; evidence: a compact with the mode off wrote a fault row for each missing key.

    def test_gone_key_on_compact_faults_when_the_mode_read_raises(self):
        """`_mode_off` except branch: an exception while reading the mode means "not off", so the fault row is still written.
        The branch is reached without editing the hook: a copy of the hook runs from a temp folder whose `_claim_ledger` stub loads the real
        module and makes `claim_audit_off` raise (the hook puts its own folder first on `sys.path`, so the stub wins). The env mode is blank, which
        the unstubbed hook reads as off and records nothing (the sibling test above): the row exists only because the read raised."""
        stubdir = os.path.join(os.path.dirname(self.root), "stub")
        os.makedirs(stubdir)
        with open(HOOK, encoding="utf-8") as f, open(os.path.join(stubdir, "claim-seal-key-provision.py"), "w", encoding="utf-8") as g:
            g.write(f.read())
        with open(os.path.join(stubdir, "_claim_ledger.py"), "w", encoding="utf-8") as g:
            g.write(
                "import importlib.util, sys\n"
                "sys.path.append(%r)\n"
                "spec = importlib.util.spec_from_file_location('_claim_ledger', %r)\n"
                "real = importlib.util.module_from_spec(spec)\n"
                "sys.modules['_claim_ledger'] = real\n"
                "spec.loader.exec_module(real)\n"
                "def _boom(*a, **k):\n"
                "    raise RuntimeError('mode read raised')\n"
                "real.claim_audit_off = _boom\n" % (HOOKS_DIR, os.path.join(HOOKS_DIR, "_claim_ledger.py")))
        log = os.path.join(os.path.dirname(self.root), "hook-errors.jsonl")
        r = subprocess.run([sys.executable, "-I", "-S", "-B", os.path.join(stubdir, "claim-seal-key-provision.py")],
                           input=json.dumps({"source": "compact", "session_id": "sGone"}).encode(), capture_output=True,
                           env=self.env(LAIATH_HOOK_ERROR_LOG=log, LAIATH_CLAIM_AUDIT=""), timeout=30)
        # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the hook's mode-read fault handling; failure was "none: new coverage of an already specified behavior"; verdict: ADDED; evidence: a raising mode read counts as not off, so the fault row is still written; action: test added.
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, b"", b""))
        with open(log, encoding="utf-8") as f:
            rows = [d for d in map(json.loads, f.read().splitlines()) if d.get("hook") == "claim-seal-key-provision"]
        self.assertEqual(len(rows), 1, rows)
        self.assertIn("never creates one", json.dumps(rows[0]))          # the line-78 fault, not the outer except
        self.assertFalse(os.path.exists(self.key_of("sGone")))

    def test_startup_with_mode_off_still_mints_the_key(self):
        r = self.start(source="startup", session="sA", LAIATH_CLAIM_AUDIT="")
        # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the hook's mode-read handling on startup; failure was "none: new coverage of an already specified behavior"; verdict: ADDED; evidence: a startup with the mode off still mints a 32-byte key silently; action: test added.
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, b"", b""))
        self.assertEqual(os.stat(self.key_of("sA")).st_size, 32)

    def test_seal_key_per_session_isolated(self):
        """UD-8 (G38): parallel sessions hold different keys; a second session's start leaves the first key untouched; rows sealed for one session
        do not verify under another's key."""
        self.start(session="sA")
        keya = self.read("sA")
        self.start(session="sB")
        self.assertNotEqual(self.read("sA"), self.read("sB"))
        self.assertEqual(self.read("sA"), keya)
        self.seal(True)
        for sid in ("sA", "sB"):
            L.append(self.root, sid, "hook_gap", None, None, {"kind": "field_unreadable", "what": sid})
        rows_a, rows_b = self.rows("sA"), self.rows("sB")
        self.assertEqual(L.verify_seals(rows_a, L.load_key(self.key_of("sA")), L.read_anchor(self.root, "sA")), [])
        self.assertTrue(L.verify_seals(rows_b, L.load_key(self.key_of("sA")), L.read_anchor(self.root, "sB")), "sB's rows verified under sA's key")

    def test_seal_check_uses_session_key(self):
        """UD-8 (G38): the writer seals with the key of its own session (`key_path(session=...)`), and `key_path` gives the per-session file, the per-run
        file when one is named (it wins in both forms), and None for an unusable session id."""
        self.start(session="sA")
        self.seal(True)
        L.append(self.root, "sA", "hook_gap", None, None, {"kind": "field_unreadable", "what": "x"})
        rows = self.rows("sA")
        self.assertTrue(rows and all("s" in r for r in rows))
        self.assertEqual(L.key_path(session="sA"), self.key_of("sA"))
        self.assertEqual(L.verify_seals(rows, L.load_key(L.key_path(session="sA")), L.read_anchor(self.root, "sA")), [])
        self.assertEqual([L.key_path(session=s) for s in ("", "  ", 5)], [None] * 3)
        self.assertEqual(L.key_path(session="../x"), os.path.join(self.keydir, ".._x.key"), "a path in the id stays inside the key folder")
        self.assertEqual(L.key_path(env={"HOME": self.home, L.KEY_FILE_ENV: self.runkey}, session="sA"), self.runkey)
        self.assertEqual(L.key_path(env={"HOME": self.home, L.KEY_FILE_ENV: self.runkey}), self.runkey)
        self.assertEqual(L.key_path(env={"HOME": self.home}), os.path.join(self.root, ".laiath", ".claim-audit", "seal.key"))

    def test_a_payload_without_a_usable_session_id_mints_nothing(self):
        for sid in (None, "", "   "):
            r = self.start(session=sid)
            self.assertEqual((r.returncode, r.stdout), (0, b""), r.stderr)
            # HOOK-CHANGE-TRIAGE: verdict: HOOK-WRONG (SID-009 M1/R7: a SessionStart hook prints no stderr; the fault goes to the fault log), evidence claim-seal-key-provision.py:_fault.
            self.assertEqual(r.stderr, b"")
        self.assertFalse(os.path.exists(self.keydir))

    def no_session_fault_rows(self, **extra):
        """Start with no `session_id`, the hook-error log redirected to a temp file; returns `(result, claim-seal-key-provision rows)`."""
        log = os.path.join(os.path.dirname(self.root), "hook-errors.jsonl")
        r = self.start(session=None, **{"LAIATH_HOOK_ERROR_LOG": log}, **extra)
        rows = []
        if os.path.exists(log):
            with open(log, encoding="utf-8") as f:
                rows = [d for d in map(json.loads, f.read().splitlines()) if d.get("hook") == "claim-seal-key-provision"]
        return r, rows

    # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the missing-session_id fault under the mode; failure was "ValueError fault rows with the claim-audit mode off"; verdict: ADDED; evidence: a payload without a session_id records no fault while the mode is off and exactly one while it is full; action: test added.
    def test_no_session_id_writes_no_fault_when_mode_off_and_one_when_full(self):
        r, rows = self.no_session_fault_rows(LAIATH_CLAIM_AUDIT="")
        self.assertEqual((r.returncode, r.stdout, r.stderr, rows), (0, b"", b"", []))
        r, rows = self.no_session_fault_rows(LAIATH_CLAIM_AUDIT="full")          # positive control: the quiet above is the mode, not a dead hook
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, b"", b""))
        self.assertEqual(len(rows), 1, rows)
        self.assertIn("no usable session_id", json.dumps(rows[0]))


class TestNeverBlocks(Case):
    def declare(self, session="s1"):
        return L.append(self.root, session, "hook_gap", None, None, {"kind": "field_unreadable", "what": "w"})

    def test_missing_key_with_seal_on_writes_unsealed_rows_and_one_gap_row(self):
        self.seal(True)
        err = io.StringIO()
        with redirect_stderr(err):
            with open(os.path.join(self.root, ".laiath", ".claim-audit"), "w") as f:          # a file where the key folder belongs: the key cannot be created
                f.write("not a dir")
            r1 = self.declare()
            r2 = self.declare()
            L.transact(self.root, "s1", lambda rows, fold: (None, [("hook_gap", None, None, {"kind": "field_unreadable", "what": "w2"}, None)]))
        self.assertTrue(r1 and r2, "a missing key never blocks the write")
        self.assertNotIn("s", r1)
        self.assertIn("seal: unverifiable", err.getvalue())
        L.transact(self.root, "s1", lambda rows, fold: (None, []))
        self.assertEqual(len(self.gaps()), 1, self.rows())

    def test_short_key_never_blocks_and_is_never_replaced(self):
        os.makedirs(os.path.dirname(self.key))
        with open(self.key, "wb") as f:
            f.write(b"x" * 31)
        self.seal(True)
        with redirect_stderr(io.StringIO()):
            row = self.declare()
        self.assertTrue(row)
        self.assertNotIn("s", row)
        with open(self.key, "rb") as f:
            self.assertEqual(len(f.read()), 31)

    def test_unreadable_key_a_directory_at_the_key_path_never_blocks(self):
        os.makedirs(self.key)
        self.seal(True)
        with redirect_stderr(io.StringIO()):
            row = self.declare()
        self.assertTrue(row)
        self.assertNotIn("s", row)

    def test_funnel_reports_unverifiable_for_a_missing_key_and_verified_after_the_hook(self):
        self.seal(True)
        self.use_runkey()                               # the funnel audit reads one key: the per-run key file
        with redirect_stderr(io.StringIO()):
            os.makedirs(self.runkey)                    # an unusable key
            self.declare()
        os.rmdir(self.runkey)
        out = CF.integrity(self.root)
        self.assertEqual((out["seal"]["status"], out["problems"]), ("unverifiable", 0), "an unsealed ledger with no key has no seal problem; nothing blocks")
        self.start(**{L.KEY_FILE_ENV: self.runkey})
        self.declare("s2")
        out = CF.integrity(self.root)
        self.assertEqual((out["seal"]["status"], out["seals"]), ("verified", {}))

    def test_seal_off_changes_nothing(self):
        self.seal(False)                                # the shipped schema has it on; a test turns it off in process only
        row = self.declare()
        self.assertNotIn("s", row)
        self.assertFalse(os.path.exists(self.key))
        self.assertEqual(self.gaps(), [])
        self.assertEqual(self.integrity()[1]["seal"]["status"], "off")

    def test_seal_enabled_in_shipped_schema(self):
        """the flag is on in `claim_schema.json` as shipped: a writer with a provisioned key seals every row."""
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
            self.assertIs(json.load(f)["integrity"]["seal"], True)

    def test_writer_never_creates_session_key(self):
        """UD-8 (G38): with the seal on and no key provisioned, the writers never mint one (only the SessionStart hook does): no key file, no
        key folder, unsealed rows, one `hook_gap(seal_key_missing)`."""
        self.seal(True)
        with redirect_stderr(io.StringIO()):
            r1 = self.declare()
            r2 = self.declare("s2")
            L.transact(self.root, "s1", lambda rows, fold: (None, [("hook_gap", None, None, {"kind": "field_unreadable", "what": "w3"}, None)]))
        self.assertTrue(r1 and r2)
        self.assertEqual(("s" in r1, "s" in r2), (False, False))
        self.assertFalse(os.path.exists(L.session_key_dir()), "a writer created the key folder")
        self.assertFalse(os.path.exists(self.key))
        self.assertEqual(len(self.gaps("s1")), 1)


class TestGuard(Case):
    def test_an_agent_write_to_the_key_is_denied_for_the_default_and_the_per_run_key(self):
        for tool, field in I.WRITE_FIELDS.items():
            self.assertEqual(I.path_hit(self.key, self.root, self.root, {"HOME": self.home}), "seal_key", tool)
        run_key = self.runkey
        env = {"HOME": self.home, L.KEY_FILE_ENV: run_key}
        self.assertEqual(I.path_hit(run_key, self.root, self.root, env), "seal_key")
        self.assertIsNone(I.path_hit(os.path.join(os.path.dirname(run_key), "other.txt"), self.root, self.root, env), "only the key file, not the run directory")
        self.assertEqual(I.path_hit(self.key, self.root, self.root, {"HOME": self.home}), "seal_key")

    def test_session_key_dir_is_protected(self):
        """UD-8 (G38, ): every file of the per-session key folder is guarded like the key itself, for the file tools and a Bash command."""
        env = {"HOME": self.home}
        for name in ("s1.key", "other.key", "s1.count"):
            self.assertEqual(I.path_hit(os.path.join(self.keydir, name), self.root, self.root, env), "seal_key", name)
        self.assertEqual(I.path_hit(self.keydir, self.root, self.root, env), "seal_key")
        v = I.bash_verdict("cp /x %s" % self.key, self.root, self.root, env)
        self.assertTrue(v, v)
        v = I.bash_verdict("rm -rf %s" % self.keydir, self.root, self.root, env)
        self.assertTrue(v, v)

    def test_a_bash_command_naming_the_key_is_denied(self):
        v = I.bash_verdict("cp /tmp/x %s" % self.key, self.root, self.root, {"HOME": self.home})
        self.assertTrue(v, v)

    # ---- a SUBAGENT caller (payload `agent_id`), no canary env (CA-5 removed CLAIM_GATE_PROVE from the shipped settings) ----

    NOW = 10_000.0

    def sub(self, tool, **tool_input):
        """A PreToolUse payload of a subagent (`agent_id` present) of session s1."""
        return {"session_id": "s1", "agent_id": "a1", "cwd": self.root, "tool_name": tool, "tool_input": tool_input, "tool_use_id": "tu1"}

    def decide(self, payload, env=None):
        """`(static verdict, static_deny, (guard_decision result, specs))` of one call with an empty ledger; the env has no `CLAIM_GATE_PROVE`."""
        env = {"HOME": self.home} if env is None else env
        v = I.static_verdict(payload, self.root, env)
        return v, I.static_deny(payload, v, env), I.guard_decision(payload, [], F.fold([], self.NOW), self.NOW, root=self.root, env=env, verdict=v)

    def test_r1_ca5_1_subagent_bash_denied(self):
        """`subagent:Bash` is in `deny_delivery_proved` (a hook deny of a subagent Bash call is delivered and blocks the call: the
        recorded A9c probe, run 1 of the interactive package), so a subagent Bash write to the seal key folder or to the ledger is DENIED with no
        canary env, in `static_deny` and in `guard_decision`; before the fix it was allowed with a `hook_gap(combo_unproved)`."""
        env = {"HOME": self.home}
        self.assertIn("subagent:Bash", S.schema()["deny_delivery_proved"])
        self.assertTrue(S.combo_proved("subagent", "Bash", env))
        for what, cmd in (("the seal key", "cp /x %s" % self.key), ("the ledger", "rm -rf .laiath/.claim-ledger")):
            v, static, (res, specs) = self.decide(self.sub("Bash", command=cmd))
            self.assertIn(v["kind"], ("hit", "marker"), what)
            self.assertEqual((static or {}).get("decision"), "deny", what)
            self.assertEqual((res["decision"], res.get("kind")), ("deny", "guard_denied"), what)
            self.assertEqual([s[0] for s in specs], ["guard_denied"], what)                      # one deny row, no hook_gap(combo_unproved)
            self.assertEqual(static["text"], res["text"], what)                                  # the static deny is the text guard_decision sends

    def test_r1_ca5_1_a_combination_outside_the_list_is_allowed_with_one_gap(self):
        """The other side of with `subagent:Bash` taken off the list a subagent Bash write is allowed and recorded once as
        `hook_gap(combo_unproved)`, so the list is what decides (no canary env, no other switch)."""
        lst = S.schema()["deny_delivery_proved"]
        saved = list(lst)
        self.addCleanup(lambda: lst.__setitem__(slice(None), saved))
        lst.remove("subagent:Bash")
        p = self.sub("Bash", command="cp /x %s" % self.key)
        _v, static, (res, specs) = self.decide(p)
        self.assertIsNone(static)
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "combo_unproved", "combo": "subagent:Bash", "slice": "S6"})])

    def test_r1_ca5_2_subagent_caller_reaches_static_deny_and_guard_decision(self):
        """a payload with `agent_id` goes through `static_deny` and `guard_decision` for a Bash write to the seal key and to the ledger, a
        file-tool write to the seal key (`subagent:Write`) and the ledger, and for an Agent dispatch. The Bash and file-tool writes are denied
        (proved combinations). The Agent dispatch is the combination `subagent:Agent`, NOT in `deny_delivery_proved`: no recorded probe shows a hook
        deny of a subagent-initiated Agent call. is closed for the subagent Bash half (probe A9c); the subagent Agent half is the deferred
        row (decision wave 6 live probe, lifetime 2026-11-14). This test pins the unproved Agent state: the null check is skipped and
        the call is allowed with one `hook_gap(combo_unproved)`, no deny. When the live probe proves it, add `subagent:Agent` to the list and flip
        this assertion."""
        for tool, ti in (("Bash", {"command": "cp /x %s" % self.key}), ("Bash", {"command": "rm -rf .laiath/.claim-ledger"}),
                         ("Write", {"file_path": self.key}), ("Edit", {"file_path": os.path.join(self.root, ".laiath", ".claim-ledger", "s1.jsonl")}),
                         ("MultiEdit", {"file_path": self.key}), ("NotebookEdit", {"notebook_path": self.key})):
            _v, static, (res, specs) = self.decide(self.sub(tool, **ti))
            self.assertEqual((static or {}).get("kind"), "guard_denied", (tool, ti))
            self.assertEqual((res["decision"], res.get("kind"), [s[0] for s in specs]), ("deny", "guard_denied", ["guard_denied"]), (tool, ti))
        agent = self.sub("Agent", subagent_type="implement", prompt="do the work")      # an implement-class type: only these are null-checked (W7 F-3)
        self.assertTrue(S.combo_proved("subagent", "Agent", {"HOME": self.home}))
        res_live, _ = SG.step_decision(agent, [], F.fold([], self.NOW), self.NOW, None, {"HOME": self.home})
        self.assertEqual((res_live["decision"], res_live.get("kind")), ("deny", "step_null_claims"))
        unprov_env = {"HOME": self.home, "_CLAIM_TEST_UNPROVE": "subagent:Agent"}
        self.assertFalse(S.combo_proved("subagent", "Agent", unprov_env))
        res, specs = SG.step_decision(agent, [], F.fold([], self.NOW), self.NOW, None, unprov_env)
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S4"})])
        main = dict(agent)
        del main["agent_id"]
        self.assertEqual(SG.step_decision(main, [], F.fold([], self.NOW), self.NOW, None, {"HOME": self.home})[0]["decision"], "deny")      # the main thread is enforced


class TestReplay(Case):
    def test_seal_on_replay_of_a_pre_activation_ledger_verifies(self):
        self.use_runkey()                                                   # the funnel audit reads one key: the per-run key file
        self.seal(False)
        for i in range(4):                                                  # a pre-activation ledger: unsealed rows, an unkeyed anchor
            L.append(self.root, "s1", "hook_gap", None, None, {"kind": "field_unreadable", "what": "old%d" % i})
        self.assertEqual(self.integrity()[1]["seal"]["status"], "off")
        self.start(**{L.KEY_FILE_ENV: self.runkey})
        self.seal(True)
        for i in range(3):
            L.append(self.root, "s1", "hook_gap", None, None, {"kind": "field_unreadable", "what": "new%d" % i})
        self.seal(False)
        rows, probs = L.read_rows(self.root, "s1")
        self.assertEqual((probs, [("s" in r) for r in rows]), ([], [False] * 4 + [True] * 3))
        self.assertEqual(L.verify_seals(rows, L.load_key(self.runkey), L.read_anchor(self.root, "s1")), [])
        rc, out = self.integrity()
        self.assertEqual((rc, out["seal"]["status"], out["seals"]), (0, "verified", {}))
        p = L.ledger_path(self.root, "s1")
        with open(p, encoding="utf-8") as f:
            text = f.read()
        with open(p, "w", encoding="utf-8") as f:
            f.write(text.replace('"new1"', '"newX"'))
        self.assertEqual(self.integrity()[0], 1, "the replay does detect a tampered row")


if __name__ == "__main__":
    unittest.main()
