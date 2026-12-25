#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Inline entry batch file-back, explicit task resolution, reader by-id and synthetic-label forms, and unwritable/by-id refusals across both registering gates.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_inline_file_back.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_inline_file_back.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_register as CR  # noqa: E402
import _claim_schema as S  # noqa: E402

DISPATCH_MOD = load_hook("claim-dispatch-gate.py")
REGISTER_MOD = load_hook("claim-author-register-gate.py")


def _entry(label="lbl-a", claim="The inline cache bound holds across restarts", downstream="plan", **extra):
    e = {
        "claim": claim,
        "label": label,
        "claim_kind": "design_premise",
        "criticality": "routine",
        "irreversible_downstream": False,
        "downstream_agent": downstream,
        "evidence": ["src/state.rs:1"],
    }
    e.update(extra)
    return e


def _dispatcher_transcript_line(prompt, name="Agent"):
    return json.dumps({
        "type": "assistant",
        "message": {
            "content": [{
                "type": "tool_use",
                "id": "toolu_1",
                "name": name,
                "input": {
                    "subagent_type": "claim-audit-dispatcher",
                    "description": "register claims",
                    "prompt": prompt,
                },
            }]
        },
    }) + "\n"


class TestInlineFileBack(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1"))
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t2"))
        open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        open(os.path.join(self.root, ".laiath", "tasks", "t2", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "other"))
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))
        os.makedirs(os.path.join(self.root, "src"))
        with open(os.path.join(self.root, "src", "state.rs"), "w", encoding="utf-8") as f:
            f.write("// state\n" * 10)
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/other\n")
        self._seq = 0

    def _clean_env(self):
        drop = (
            "CLAIM_GATE_BYPASS", "CLAIM_GATE_PROVE", "CLAIM_GATE_PROVE_UPDATE",
            "CLAIM_GATE_PROVE_REG_UPDATE", "LAIATH_HOOK_TEST_CHECKOUT", "PYTEST_CURRENT_TEST",
        )
        env = {k: v for k, v in os.environ.items() if k not in drop}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        return env

    def _run_mod(self, mod, payload):
        stdin = mock.Mock()
        stdin.buffer = io.BytesIO(json.dumps(payload).encode("utf-8"))
        out = io.StringIO()
        with mock.patch.dict(os.environ, self._clean_env(), clear=True), \
                mock.patch.object(sys, "stdin", stdin), \
                contextlib.redirect_stdout(out):
            mod.main()
        raw = out.getvalue().strip()
        return json.loads(raw) if raw else None

    def _dispatch(self, prompt, session="s1", agent_id=None, agent_type=None):
        self._seq += 1
        payload = {
            "session_id": session,
            "tool_use_id": f"tu_{self._seq}",
            "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": prompt},
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
        if agent_type is not None:
            payload["agent_type"] = agent_type
        return self._run_mod(DISPATCH_MOD, payload)

    def _register_stop(self, transcript, session="s1", agent_id="a1", agent_type="red-team"):
        tpath = os.path.join(self.root, f"transcript-{session}-{agent_id}.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(transcript)
        payload = {
            "session_id": session,
            "agent_id": agent_id,
            "agent_type": agent_type,
            "cwd": self.root,
            "agent_transcript_path": tpath,
        }
        return self._run_mod(REGISTER_MOD, payload)

    def _seed_unintercepted(self, session, owner):
        L.append(self.root, session, "hook_gap", None, None, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S1"})
        L.append(self.root, session, "child_launched", None, owner, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})

    def _declared(self, session):
        return [r for r in L.read_rows(self.root, session)[0] if r.get("kind") == "declared"]

    def _dropped(self, session):
        return [r for r in L.read_rows(self.root, session)[0]
                if r.get("kind") == "hook_gap" and (r.get("data") or {}).get("what") == "entry_dropped"]

    def test_inline_batch_filed_back(self):
        # Basic filed-back via dispatch gate: file exists, stamped id, yaml_entries round-trips, task_claim_files lists it
        e1 = _entry(label="fb-1")
        prompt = "Task: .laiath/tasks/t1\n```json\n" + json.dumps([e1]) + "\n```"
        out = self._dispatch(prompt, session="s-fb", agent_id="a1", agent_type="red-team")
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "allow")
        fpath = os.path.join(self.root, ".laiath", "tasks", "t1", "claims", "red-team-inline-c1.yaml")
        self.assertTrue(os.path.isfile(fpath))
        with open(fpath, encoding="utf-8") as f:
            entries, probs = CR.yaml_entries(f.read())
        self.assertEqual(probs, [])
        # the dispatch gate also records the hook-written `dispatches` item in the file that holds the claim
        self.assertEqual([{k: v for k, v in e.items() if k != "dispatches"} for e in entries], [dict(e1, claim_id="c1")])
        self.assertEqual(len(json.loads(entries[0]["dispatches"])), 1)
        self.assertIn(fpath, CR.task_claim_files(self.root, ".laiath/tasks/t1", which="own"))

        # Row (i): render/read-back with NO registration covering every claim_fields.optional key at run time
        opt = S.schema()["claim_fields"]["optional"]
        sample_opt = {
            "claim_id": "c9",
            "supersedes": "c1",
            "ext_ref": "s0:c2",
            "reason_pass_wrong": "the earlier pass missed an edge case",
            "amendment": {"reason": "refined after finding", "addresses": ["f1.1.1", "f1.1.2"]},
            "withdraw": {"reason": "no longer needed"},
        }
        full_entry = _entry(label="all-opt")
        for k in opt:
            if k in sample_opt:
                full_entry[k] = sample_opt[k]
        self.assertEqual(CR.yaml_entries(CR.render_inline([full_entry])), ([full_entry], []))

        # Row (ii): filed-back entry holding every optional key except by-id keys (claim_id, withdraw)
        L.append(self.root, "s-row2", "declared", "c1", "s-row2:main",
                 S.entry_to_data(_entry(label="base-pass"), "declared", S.evidence_hashes(["src/state.rs:1"], self.root), task=".laiath/tasks/t1"))
        L.append(self.root, "s-row2", "dispatched", "c1", "s-row2:main", {"round": 1})
        L.append(self.root, "s-row2", "verdict", "c1", "s-row2:d", {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True})
        L.append(self.root, "s-row2", "verdict", "c1", "s-row2:d", {"round": 1, "revision": 1, "seat": "s1", "verdict": "CONFIRM", "prompt_ok": True})
        e_sup = _entry(label="sup-opt", claim="Superseding claim for row ii", supersedes="c1", reason_pass_wrong="old pass missed boundary")
        out_sup = self._dispatch("For .laiath/tasks/t1:\n```json\n" + json.dumps([e_sup]) + "\n```", session="s-row2")
        self.assertEqual(out_sup["hookSpecificOutput"]["permissionDecision"], "allow")
        sup_file = os.path.join(self.root, ".laiath", "tasks", "t1", "claims", "main-inline-c2.yaml")
        self.assertTrue(os.path.isfile(sup_file))
        with open(sup_file, encoding="utf-8") as f:
            ents_sup, probs_sup = CR.yaml_entries(f.read())
            self.assertEqual(([{k: v for k, v in e.items() if k != "dispatches"} for e in ents_sup], probs_sup), ([dict(e_sup, claim_id="c2")], []))

        L.append(self.root, "s-ext-src", "declared", "c1", "s-ext-src:main",
                 S.entry_to_data(_entry(label="ext-pass"), "declared", S.evidence_hashes(["src/state.rs:1"], self.root), task=".laiath/tasks/t1"))
        L.append(self.root, "s-ext-src", "dispatched", "c1", "s-ext-src:main", {"round": 1})
        L.append(self.root, "s-ext-src", "verdict", "c1", "s-ext-src:d", {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True})
        L.append(self.root, "s-ext-src", "verdict", "c1", "s-ext-src:d", {"round": 1, "revision": 1, "seat": "s1", "verdict": "CONFIRM", "prompt_ok": True})
        e_ext = _entry(label="ext-opt", claim="External successor claim for row ii", ext_ref="s-ext-src:c1", reason_pass_wrong="cross-session pass changed")
        out_ext = self._dispatch("For .laiath/tasks/t1:\n```json\n" + json.dumps([e_ext]) + "\n```", session="s-row2")
        self.assertEqual(out_ext["hookSpecificOutput"]["permissionDecision"], "allow")
        ext_file = os.path.join(self.root, ".laiath", "tasks", "t1", "claims", "main-inline-c3.yaml")
        self.assertTrue(os.path.isfile(ext_file))
        with open(ext_file, encoding="utf-8") as f:
            ents_ext, probs_ext = CR.yaml_entries(f.read())
            self.assertEqual(([{k: v for k, v in e.items() if k != "dispatches"} for e in ents_ext], probs_ext), ([dict(e_ext, claim_id="c3")], []))

        # Row (iii): reader rows
        # (iii-a) YAML withdraw entry with no claim reads as one entry
        wd_yaml = (
            "claims:\n"
            "  - claim_id: c1\n"
            "    label: wd-lbl\n"
            "    withdraw:\n"
            "      reason: \"claim superseded before review\"\n"
        )
        wd_entries, wd_probs = CR.yaml_entries(wd_yaml)
        self.assertEqual(wd_probs, [])
        self.assertEqual(wd_entries, [{"claim_id": "c1", "label": "wd-lbl", "withdraw": {"reason": "claim superseded before review"}}])

        # (iii-b) by-id amend entry without label reads with no label key (no synthetic label)
        byid_yaml = (
            "claims:\n"
            "  - claim: \"Amended claim without label\"\n"
            "    claim_id: c1\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: plan\n"
            "    amendment:\n"
            "      reason: \"clarified scope\"\n"
            "    evidence:\n"
            "      - \"src/state.rs:1\"\n"
        )
        byid_entries, byid_probs = CR.yaml_entries(byid_yaml)
        self.assertEqual(byid_probs, [])
        self.assertNotIn("label", byid_entries[0])

        # (iii-c) NEW entry without label reads with claim-<k>-<8 hex of sha1(norm_text(claim))>, and different texts get different labels
        txt_a = "First   label-less   claim text"
        txt_b = "Second  label-less   claim text"
        exp_a = "claim-1-" + hashlib.sha1(S.norm_text(txt_a).encode("utf-8")).hexdigest()[:8]
        exp_b = "claim-1-" + hashlib.sha1(S.norm_text(txt_b).encode("utf-8")).hexdigest()[:8]
        yaml_a = f"claims:\n  - claim: \"{txt_a}\"\n    evidence:\n      - \"src/state.rs:1\"\n"
        yaml_b = f"claims:\n  - claim: \"{txt_b}\"\n    evidence:\n      - \"src/state.rs:1\"\n"
        ea, pa = CR.yaml_entries(yaml_a)
        eb, pb = CR.yaml_entries(yaml_b)
        self.assertEqual((pa, pb), ([], []))
        self.assertEqual(ea[0]["label"], exp_a)
        self.assertEqual(eb[0]["label"], exp_b)
        self.assertNotEqual(ea[0]["label"], eb[0]["label"])

        # (iii-d) label-less new entry is stamped, reads back with claim_id and no label, differing only by claim_id line
        stamped_a = CR.stamp_yaml_claim_ids(yaml_a, {exp_a: "c4"})
        self.assertIsNotNone(stamped_a)
        in_lines = yaml_a.splitlines()
        out_lines = stamped_a.splitlines()
        self.assertEqual(len(out_lines), len(in_lines) + 1)
        self.assertEqual(out_lines[:2], in_lines[:2])
        self.assertEqual(out_lines[2], "    claim_id: c4")
        self.assertEqual(out_lines[3:], in_lines[2:])
        sa_entries, sa_probs = CR.yaml_entries(stamped_a)
        self.assertEqual(sa_probs, [])
        self.assertEqual(sa_entries[0].get("claim_id"), "c4")
        self.assertNotIn("label", sa_entries[0])

        # Row (iv): tasked inline batch holding a claim_id entry: dispatch gate refuses entry, register gate drops it, no file, no declared row
        byid_inline = _entry(label="byid-inline", claim_id="c1", amendment={"reason": "fix"})
        t2_claims = os.path.join(self.root, ".laiath", "tasks", "t2", "claims")
        self.assertFalse(os.path.exists(t2_claims))
        dg_refuse = self._dispatch("For .laiath/tasks/t2:\n```json\n" + json.dumps([byid_inline]) + "\n```", session="s-iv")
        self.assertEqual(dg_refuse["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("(entry)", dg_refuse["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertIn("a by-id entry is changed in the batch file that holds the claim: edit it there and send CLAIMS-YAML:",
                      dg_refuse["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual(self._declared("s-iv"), [])
        self.assertFalse(os.path.exists(t2_claims))

        self._seed_unintercepted("s-iv-rg", "s-iv-rg:a1")
        rg_prompt = "For .laiath/tasks/t2:\n```json\n" + json.dumps([byid_inline]) + "\n```"
        rg_out1 = self._register_stop(_dispatcher_transcript_line(rg_prompt), session="s-iv-rg", agent_id="a1", agent_type="red-team")
        self.assertEqual(rg_out1["decision"], "block")
        self.assertEqual(self._declared("s-iv-rg"), [])
        self.assertFalse(os.path.exists(t2_claims))
        # Second stop drops it to entry_dropped without creating file or declared row
        rg_out2 = self._register_stop(_dispatcher_transcript_line(rg_prompt), session="s-iv-rg", agent_id="a1", agent_type="red-team")
        self.assertIsNone(rg_out2)
        self.assertEqual(len(self._dropped("s-iv-rg")), 1)
        self.assertEqual(self._declared("s-iv-rg"), [])
        self.assertFalse(os.path.exists(t2_claims))

    def test_inline_plan_batch_enters_null_set(self):
        e = _entry(label="plan-inline", downstream="implement")
        prompt = "Register for .laiath/tasks/t1:\n```json\n" + json.dumps([e]) + "\n```"
        out = self._dispatch(prompt, session="s-plan", agent_id="p1", agent_type="plan")
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "allow")
        expected = os.path.join(self.root, ".laiath", "tasks", "t1", "claims", "plan-inline-c1.yaml")
        self.assertTrue(os.path.isfile(expected))
        self.assertIn(expected, CR.task_claim_files(self.root, ".laiath/tasks/t1", which="null"))

    def test_inline_without_task_stays_taskless(self):
        e1 = _entry(label="taskless-dg")
        out = self._dispatch(json.dumps([e1]), session="s-tl", agent_id="a1", agent_type="red-team")
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "allow")
        decl = self._declared("s-tl")
        self.assertEqual(len(decl), 1)
        self.assertEqual(decl[0]["data"]["task"], "")
        self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/t1", which="own"), [])
        self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/other", which="own"), [])

        # Register gate on taskless inline call stays taskless and writes no file
        self._seed_unintercepted("s-tl-rg", "s-tl-rg:a1")
        e2 = _entry(label="taskless-rg", claim="Taskless claim registered at stop")
        rg_out = self._register_stop(_dispatcher_transcript_line(json.dumps([e2])), session="s-tl-rg", agent_id="a1", agent_type="red-team")
        self.assertEqual(rg_out["decision"], "block")
        decl_rg = self._declared("s-tl-rg")
        self.assertEqual(len(decl_rg), 1)
        self.assertEqual(decl_rg[0]["data"]["task"], "")
        self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/other", which="own"), [])

        # Taskless inline batch keeps today's by-id amend handling and writes no file
        am = _entry(label="taskless-dg", claim_id="c1", claim="Amended taskless claim text", amendment={"reason": "refined"})
        out_am = self._dispatch(json.dumps([am]), session="s-tl", agent_id="a1", agent_type="red-team")
        self.assertEqual(out_am["hookSpecificOutput"]["permissionDecision"], "allow")
        self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/other", which="own"), [])

    def test_inline_refused_batch_writes_nothing(self):
        bad = _entry(label="bad-ev", evidence=["src/missing.rs:1"])
        out = self._dispatch("For .laiath/tasks/t1:\n```json\n" + json.dumps([bad]) + "\n```", session="s-ref")
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(self._declared("s-ref"), [])
        self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/t1", which="own"), [])

        # Row: OS error on the create records inline-file-write with the ids
        real_open = os.open

        def fail_inline_create(path, flags, mode=0o777, *args, **kwargs):
            if "-inline-" in os.path.basename(str(path)):
                raise OSError("simulated disk full")
            return real_open(path, flags, mode, *args, **kwargs)

        good = _entry(label="os-err-lbl")
        with mock.patch("os.open", side_effect=fail_inline_create):
            ok = self._dispatch("For .laiath/tasks/t1:\n```json\n" + json.dumps([good]) + "\n```", session="s-oserr")
        self.assertEqual(ok["hookSpecificOutput"]["permissionDecision"], "allow")
        self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/t1", which="own"), [])
        ep = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        with open(ep, encoding="utf-8") as f:
            events = [json.loads(ln) for ln in f if ln.strip()]
        err_denies = [ev for ev in events if ev.get("event_name") == "hook.deny" and ev.get("kind") == "error"]
        self.assertTrue(any("inline-file-write" in ev.get("reason", "") and "c1" in ev.get("reason", "") for ev in err_denies), err_denies)

    def test_inline_task_explicit_only(self):
        # Table: no task path / one / two paths outside JSON array, with .current-task pointing to another task
        inside_only = _entry(label="inside-only", evidence=[".laiath/tasks/t1/plan.md:1"])
        cases = [
            ("bare-json", json.dumps([inside_only]), ""),
            ("inside-array-only", "Check this:\n```json\n" + json.dumps([inside_only]) + "\n```", ""),
            ("one-task", "For .laiath/tasks/t1:\n```json\n" + json.dumps([inside_only]) + "\n```", ".laiath/tasks/t1"),
            ("two-tasks", "For .laiath/tasks/t1 and .laiath/tasks/t2:\n```json\n" + json.dumps([inside_only]) + "\n```", ""),
            ("missing-dir", "For .laiath/tasks/no-such-task:\n```json\n" + json.dumps([inside_only]) + "\n```", ""),
        ]
        for name, txt, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(CR.inline_task(txt, self.root), expected)

        # batch_task with falsy root returns "" without touching filesystem
        self.assertEqual(CR.batch_task("CLAIMS-YAML: .laiath/tasks/t1/claims/main-a.yaml", None), "")
        self.assertEqual(CR.batch_task("For .laiath/tasks/t1:\n```json\n[]\n```", ""), "")

        # Register gate CLAIMS-YAML: call sets declared task == .laiath/tasks/t1
        c1_dir = os.path.join(self.root, ".laiath", "tasks", "t1", "claims")
        c2_dir = os.path.join(self.root, ".laiath", "tasks", "t2", "claims")
        os.makedirs(c1_dir, exist_ok=True)
        os.makedirs(c2_dir, exist_ok=True)
        y1 = os.path.join(c1_dir, "red-team-1.yaml")
        y2 = os.path.join(c2_dir, "red-team-2.yaml")
        with open(y1, "w", encoding="utf-8") as f:
            f.write(CR.render_inline([_entry(label="shared-lbl", claim="Claim one in task one")]))
        with open(y2, "w", encoding="utf-8") as f:
            f.write(CR.render_inline([_entry(label="t2-lbl", claim="Claim two in task two")]))

        # Two CLAIMS-YAML: calls of two tasks + one taskless inline call in ONE stop:
        # each entry gets its own call's task, and each file is stamped only with its own entry's id
        self._seed_unintercepted("s-multi", "s-multi:a1")
        e_tl = _entry(label="inline-tl-lbl", claim="Taskless inline claim in mixed stop")
        tr = (
            _dispatcher_transcript_line("CLAIMS-YAML: .laiath/tasks/t1/claims/red-team-1.yaml")
            + _dispatcher_transcript_line("CLAIMS-YAML: .laiath/tasks/t2/claims/red-team-2.yaml")
            + _dispatcher_transcript_line(json.dumps([e_tl]))
        )
        out_m = self._register_stop(tr, session="s-multi", agent_id="a1", agent_type="red-team")
        self.assertEqual(out_m["decision"], "block")
        decl_m = self._declared("s-multi")
        self.assertEqual([(r["claim_id"], r["data"]["label"], r["data"]["task"]) for r in decl_m], [
            ("c1", "shared-lbl", ".laiath/tasks/t1"),
            ("c2", "t2-lbl", ".laiath/tasks/t2"),
            ("c3", "inline-tl-lbl", ""),
        ])
        with open(y1, encoding="utf-8") as f:
            y1_e, _ = CR.yaml_entries(f.read())
        with open(y2, encoding="utf-8") as f:
            y2_e, _ = CR.yaml_entries(f.read())
        self.assertEqual([(x["label"], x.get("claim_id")) for x in y1_e], [("shared-lbl", "c1")])
        self.assertEqual([(x["label"], x.get("claim_id")) for x in y2_e], [("t2-lbl", "c2")])

        # Round 6 A6-3: two files hold one label for two different claims; file 1 (already c1) is NOT overwritten by file 2's c2
        y1_a6 = os.path.join(c1_dir, "red-team-a6.yaml")
        y2_a6 = os.path.join(c2_dir, "red-team-a6.yaml")
        with open(y1_a6, "w", encoding="utf-8") as f:
            f.write(CR.render_inline([_entry(label="same-lbl", claim="Claim A already registered", claim_id="c1")]))
        with open(y2_a6, "w", encoding="utf-8") as f:
            f.write(CR.render_inline([_entry(label="same-lbl", claim="Claim B in second file")]))
        self._seed_unintercepted("s-a6", "s-a6:a1")
        L.append(self.root, "s-a6", "declared", "c1", "s-a6:a1",
                 S.entry_to_data(_entry(label="same-lbl", claim="Claim A already registered"), "declared",
                                 S.evidence_hashes(["src/state.rs:1"], self.root), task=".laiath/tasks/t1"))
        L.append(self.root, "s-a6", "dispatched", "c1", "s-a6:a1", {"round": 1})
        L.append(self.root, "s-a6", "verdict", "c1", "s-a6:d", {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True})
        L.append(self.root, "s-a6", "verdict", "c1", "s-a6:d", {"round": 1, "revision": 1, "seat": "s1", "verdict": "CONFIRM", "prompt_ok": True})
        tr_a6 = (
            _dispatcher_transcript_line("CLAIMS-YAML: .laiath/tasks/t1/claims/red-team-a6.yaml")
            + _dispatcher_transcript_line("CLAIMS-YAML: .laiath/tasks/t2/claims/red-team-a6.yaml")
        )
        out_a6 = self._register_stop(tr_a6, session="s-a6", agent_id="a1", agent_type="red-team")
        self.assertEqual(out_a6["decision"], "block")
        with open(y1_a6, encoding="utf-8") as f:
            e_y1_a6, _ = CR.yaml_entries(f.read())
        with open(y2_a6, encoding="utf-8") as f:
            e_y2_a6, _ = CR.yaml_entries(f.read())
        self.assertEqual(e_y1_a6[0].get("claim_id"), "c1")
        self.assertEqual(e_y2_a6[0].get("claim_id"), "c2")

        # Written-file path _unintercepted declares each entry with the task of the file it was read from
        y_unint = os.path.join(c1_dir, "red-team-unint.yaml")
        with open(y_unint, "w", encoding="utf-8") as f:
            f.write(CR.render_inline([_entry(label="unint-lbl", claim="Written claim file read at unintercepted stop")]))
        self._seed_unintercepted("s-unint", "s-unint:a1")
        write_line = json.dumps({
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "id": "tw1", "name": "Write", "input": {"file_path": y_unint, "content": "x"}}]},
        }) + "\n"
        out_unint = self._register_stop(write_line, session="s-unint", agent_id="a1", agent_type="red-team")
        self.assertEqual(out_unint["decision"], "block")
        decl_unint = self._declared("s-unint")
        self.assertEqual(len(decl_unint), 1)
        self.assertEqual(decl_unint[0]["data"]["task"], ".laiath/tasks/t1")

        # Dispatch-gate CLAIMS-YAML: row (needs 's _claim_gate.py:490 change; green from on)
        y_dg = os.path.join(c1_dir, "main-dg.yaml")
        with open(y_dg, "w", encoding="utf-8") as f:
            f.write(CR.render_inline([_entry(label="dg-yaml-lbl", claim="Dispatch gate YAML path task row")]))
        out_dg = self._dispatch("CLAIMS-YAML: .laiath/tasks/t1/claims/main-dg.yaml", session="s-dg-yaml")
        self.assertEqual(out_dg["hookSpecificOutput"]["permissionDecision"], "allow")
        self.assertEqual(self._declared("s-dg-yaml")[0]["data"]["task"], ".laiath/tasks/t1")

    def test_inline_unwritable_entry_refused(self):
        bad_num = _entry(label="bad-num", claim=12345)
        bad_dict = _entry(label="bad-dict", amendment={"reason": "fix", "nested": {"k": "v"}})
        for tag, bad in (("number", bad_num), ("nested-dict", bad_dict)):
            with self.subTest(case=tag):
                prompt = "For .laiath/tasks/t1:\n```json\n" + json.dumps([bad]) + "\n```"
                dg = self._dispatch(prompt, session=f"s-uw-{tag}")
                self.assertEqual(dg["hookSpecificOutput"]["permissionDecision"], "deny")
                self.assertIn("(entry)", dg["hookSpecificOutput"]["permissionDecisionReason"])
                self.assertIn("use CLAIMS-YAML:", dg["hookSpecificOutput"]["permissionDecisionReason"])
                self.assertEqual(self._declared(f"s-uw-{tag}"), [])
                self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/t1", which="own"), [])

                sess = f"s-uw-rg-{tag}"
                self._seed_unintercepted(sess, f"{sess}:a1")
                tr = _dispatcher_transcript_line(prompt)
                rg1 = self._register_stop(tr, session=sess, agent_id="a1", agent_type="red-team")
                self.assertEqual(rg1["decision"], "block")
                rg2 = self._register_stop(tr, session=sess, agent_id="a1", agent_type="red-team")
                self.assertIsNone(rg2)
                self.assertEqual(len(self._dropped(sess)), 1)
                self.assertEqual(self._declared(sess), [])
                self.assertEqual(CR.task_claim_files(self.root, ".laiath/tasks/t1", which="own"), [])

    def test_register_gate_stop_files_back_inline(self):
        self._seed_unintercepted("s-rg-fb", "s-rg-fb:a1")
        e = _entry(label="rg-fb-lbl", claim="Stop registration files back inline batch")
        prompt = "Task .laiath/tasks/t1\n```json\n" + json.dumps([e]) + "\n```"
        out = self._register_stop(_dispatcher_transcript_line(prompt), session="s-rg-fb", agent_id="a1", agent_type="red-team")
        self.assertEqual(out["decision"], "block")
        self.assertIn("rg-fb-lbl -> c1 (REGISTERED)", out["reason"])
        decl = self._declared("s-rg-fb")
        self.assertEqual(len(decl), 1)
        self.assertEqual(decl[0]["data"]["task"], ".laiath/tasks/t1")
        fpath = os.path.join(self.root, ".laiath", "tasks", "t1", "claims", "red-team-inline-c1.yaml")
        self.assertTrue(os.path.isfile(fpath))
        with open(fpath, encoding="utf-8") as f:
            entries, probs = CR.yaml_entries(f.read())
        self.assertEqual(probs, [])
        self.assertEqual(entries, [dict(e, claim_id="c1")])
        self.assertIn(fpath, CR.task_claim_files(self.root, ".laiath/tasks/t1", which="own"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
