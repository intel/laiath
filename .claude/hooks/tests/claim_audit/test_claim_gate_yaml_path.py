#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The path form of the entry container of `_claim_gate._register` (`_claim_schema.parse_entries`): a registration call whose prompt is one line
`CLAIMS-YAML: <repo-relative path>[#<label>,<label>...]` registers the claims of that YAML file (read by the gate with
`_claim_register.yaml_entries`), so the gate parses the YAML file directly without copying claim text.

  * (a) two entries by path: deny `registered`, two `declared` rows owned `<session>:main`, the id lines in the tail;
  * (b) `#label` selects 1 of 4 entries;
  * (c) 4 entries and no selection: `batch` refusal, no row;
  * (d) a path outside `.laiath/tasks/`, a missing path, an escape by `..`, a symlink that leaves the tasks directory, an unknown label and
        an unreadable YAML: `entry` refusal, no row;
  * (e) a bare or fenced json array wins over a `CLAIMS-YAML:` line;
  * (f) an author that registers via `CLAIMS-YAML:` on its own file and passes audit is released on stop;
  * the dispatcher prompt that names a YAML path is denied by none of the hooks that match an `Agent` call;
  * `ext_refs` reads the same path form as the registration, so an entry's `ext_ref` is pre-resolved from the other ledger;
  * the path guard refuses an in-tree `..` path and a backslash path by its lexical check alone.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_gate_yaml_path.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_gate_yaml_path.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import FILES, SESSION, T0, Led as AuthorLed, decide as author_decide, ret  # noqa: E402
from test_claim_author_register_from_yaml import yaml_of  # noqa: E402
from test_claim_gate_decision import NOW, OWNER, PROVE, Led, agent, entry, kinds, passed  # noqa: E402

TASK = ".laiath/tasks/t1"
FOUR = yaml_of(*[(f"Premise number {i} holds", f"premise-{i}") for i in range(1, 5)])
TWO = yaml_of(("The cache is bounded by the size cap", "cache-bounded"), ("The eviction order is oldest first", "evict-oldest"))


class Case(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1"))
        open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        os.makedirs(os.path.join(self.root, "src"))
        with open(os.path.join(self.root, "src", "a.py"), "w", encoding="utf-8") as f:
            f.write("CAP = 4\n")

    def write(self, text, rel=f"{TASK}/claims/main-a.yaml"):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return rel

    def decide(self, prompt, led=None, unprove_reg_update=False):
        led = led or Led()
        env = dict(PROVE, _CLAIM_TEST_UNPROVE_REG_UPDATE="main:Agent,subagent:Agent") if unprove_reg_update else PROVE
        return G.gate_decision(agent(prompt), led.rows, led.fold(), NOW, {}, root=self.root, env=env)

    def refused(self, prompt, kind):
        r, specs = self.decide(prompt)
        self.assertEqual((r["decision"], r["kind"]), ("deny", kind), r)
        self.assertEqual([s[0] for s in specs], ["reg_denied"], specs)
        self.assertEqual(specs[0][3]["kind"], kind)
        return r


class TestPathForm(Case):
    def test_a_two_entries_by_path_are_registered_for_main(self):
        rel = self.write(TWO)
        r, specs = self.decide(f"CLAIMS-YAML: {rel}")
        self.assertEqual((r["decision"], r["kind"]), ("allow", "registered"), r)
        self.assertEqual(kinds(specs), ["declared", "declared"])
        self.assertEqual([(s[1], s[2], s[3]["label"]) for s in specs],
                         [("c1", OWNER, "cache-bounded"), ("c2", OWNER, "evict-oldest")])
        self.assertEqual(specs[0][3]["text"], "The cache is bounded by the size cap")
        self.assertIn("cache-bounded -> c1 (REGISTERED)", r["id_lines"])
        self.assertIn("evict-oldest -> c2 (REGISTERED)", r["id_lines"])
        # Step-1 fallback remains intact when registration_update_proved is unproved via test dict
        r_fb, _ = self.decide(f"CLAIMS-YAML: {rel}", unprove_reg_update=True)
        self.assertEqual((r_fb["decision"], r_fb["kind"]), ("deny", "registered"), r_fb)

    def test_b_label_selection_takes_one_of_four(self):
        rel = self.write(FOUR)
        r, specs = self.decide(f"CLAIMS-YAML: {rel}#premise-2")
        self.assertEqual((r["decision"], r["kind"]), ("allow", "registered"), r)
        self.assertEqual([(s[1], s[3]["label"]) for s in specs], [("c1", "premise-2")])
        r, specs = self.decide(f"CLAIMS-YAML: {rel}#premise-4, premise-1")
        self.assertEqual([s[3]["label"] for s in specs], ["premise-1", "premise-4"])      # file order

    def test_c_four_entries_without_selection_are_a_batch_refusal(self):
        rel = self.write(FOUR)
        r = self.refused(f"CLAIMS-YAML: {rel}", "batch")
        self.assertIn("4", r["text"])
        self.assertIn(S.const("batch_cap").__str__(), r["text"])

    def test_d_a_path_outside_the_tasks_directory_or_missing_is_an_entry_refusal(self):
        outside = self.write(TWO, rel="tasks/outside.yaml")
        for prompt in (f"CLAIMS-YAML: {outside}",                                  # a repo path outside .laiath/tasks/
                       f"CLAIMS-YAML: {TASK}/no-such.yaml",                        # missing
                       f"CLAIMS-YAML: {TASK}/../../../tasks/outside.yaml",         # an escape by `..`
                       f"CLAIMS-YAML: /etc/hostname",                              # absolute
                       f"CLAIMS-YAML: {TASK}"):                                    # a directory
            self.refused(prompt, "entry")

    def test_d_the_not_found_and_outside_texts_name_the_resolved_root(self):
        # HOOK-CHANGE-TRIAGE verdict: ADDED. New deny wording: the refusal names the absolute root the path was
        # resolved against, so a git-worktree caller sees which tree the gate read.
        outside = self.write(TWO, rel="tasks/outside.yaml")
        for prompt in (f"CLAIMS-YAML: {TASK}/no-such.yaml",                        # not found
                       f"CLAIMS-YAML: {outside}"):                                 # outside .laiath/tasks/
            r = self.refused(prompt, "entry")
            self.assertIn(self.root, r["text"])

    def test_d_a_symlink_that_leaves_the_tasks_directory_is_refused(self):
        self.write(TWO, rel="tasks/real.yaml")
        os.symlink(os.path.join(self.root, "tasks", "real.yaml"), os.path.join(self.root, TASK, "link.yaml"))
        self.refused(f"CLAIMS-YAML: {TASK}/link.yaml", "entry")

    def test_d_an_unknown_label_a_yaml_problem_and_an_oversize_file_are_entry_refusals(self):
        rel = self.write(TWO)
        r = self.refused(f"CLAIMS-YAML: {rel}#nope", "entry")
        self.assertIn("nope", r["text"])
        bad = self.write("claims: []\n", rel=f"{TASK}/claims/main-empty.yaml")
        r = self.refused(f"CLAIMS-YAML: {bad}", "entry")
        self.assertIn("lists no claim", r["text"])
        big = self.write(TWO + "# " + "x" * (1024 * 1024) + "\n", rel=f"{TASK}/claims/main-big.yaml")
        self.refused(f"CLAIMS-YAML: {big}", "entry")

    def test_d_two_path_lines_are_an_entry_refusal(self):
        rel = self.write(TWO)
        self.refused(f"CLAIMS-YAML: {rel}#cache-bounded\nCLAIMS-YAML: {rel}#evict-oldest", "entry")

    def test_d_without_a_root_the_path_form_is_an_entry_refusal(self):
        rel = self.write(TWO)
        led = Led()
        r, specs = G.gate_decision(agent(f"CLAIMS-YAML: {rel}"), led.rows, led.fold(), NOW, {}, root=None, env=PROVE)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "entry"), r)

    def test_e_a_fenced_json_array_wins_over_a_path_line(self):
        rel = self.write(TWO)
        for prompt in (f"CLAIMS-YAML: {rel}\n```json\n{json.dumps([entry()])}\n```",
                       f"```json\n{json.dumps([entry()])}\n```\nCLAIMS-YAML: {rel}#cache-bounded"):
            r, specs = self.decide(prompt)
            self.assertEqual((r["decision"], r["kind"]), ("allow", "registered"), r)
            self.assertEqual([s[3]["label"] for s in specs], ["l1"], prompt)

    def test_a_prompt_without_array_or_path_line_is_still_the_old_entry_refusal(self):
        r = self.refused("register the claims of the task", "entry")
        self.assertIn("JSON array", r["text"])


class TestHoldReleasedAfterPath(Case):
    def test_f_an_author_is_released_after_the_path_call(self):
        rel = self.write(TWO, rel=f"{TASK}/claims/profiling-cache.yaml")
        report = ret(claims=("cache-bounded",), artifact="out.md")
        led = AuthorLed()
        res, specs = author_decide(led, "no block", agent="profiling", now=T0 + 100)     # a hold opened by an earlier stop (no claim yet)
        self.assertEqual(res["kind"], "author-no-claim")
        led.rows = L.pseudo_rows(led.rows, specs, T0 + 100)
        now = T0 + 200
        sub = {"session_id": SESSION, "agent_id": "a1", "agent_type": "profiling", "tool_use_id": "t9", "tool_name": "Agent",
               "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}#cache-bounded"}}
        r, specs = G.gate_decision(sub, led.rows, F.fold(led.rows, now), now, {}, root=self.root, env=PROVE)
        self.assertEqual((r["decision"], r["kind"]), ("allow", "registered"), r)
        led.rows = L.pseudo_rows(led.rows, specs, now)
        led.add("dispatched", "c1", now + 1, f"{SESSION}:a1", round=1)
        for s in ("s0", "s1"):
            led.add("verdict", "c1", now + 2, f"{SESSION}:a1", round=1, revision=1, seat=s, verdict="CONFIRM", prompt_ok=True)
        res, specs = author_decide(led, report, agent="profiling", waited=True, now=T0 + 300)
        self.assertEqual((res["decision"], res["why"]), ("allow", "closed"), res)


class TestExtRefsPathForm(Case):
    """`ext_refs` gets the repo root the path form needs, so a path-form entry with an `ext_ref` is not refused as `read_error`."""

    EXT = '    ext_ref: "o:c1"\n    reason_pass_wrong: "the old claim was wrong"\n'

    def prompt(self):
        rel = self.write(yaml_of(("The cache is bounded by the size cap", "cache-bounded")) + self.EXT)
        return f"CLAIMS-YAML: {rel}"

    def test_ext_refs_returns_the_target_of_a_path_form_entry(self):
        payload = agent(self.prompt())
        self.assertEqual(G.ext_refs(payload, self.root), ["o:c1"])
        self.assertEqual(G.ext_refs(payload), [])                     # no root: the path form is not read, nothing named

    def test_ext_refs_stays_total_for_a_bad_path_or_root(self):
        for prompt in ("CLAIMS-YAML: .laiath/tasks/t1/no-such.yaml", "CLAIMS-YAML: /etc/hostname", "CLAIMS-YAML: \x00"):
            self.assertEqual(G.ext_refs(agent(prompt), self.root), [])
        self.assertEqual(G.ext_refs(agent(self.prompt()), 5), [])

    def test_a_registration_with_the_preresolved_ext_map_is_not_a_read_error(self):
        payload = agent(self.prompt())
        other = passed(Led().declare("c1", "o1", owner="o:main"))
        of = other.fold()
        ext = {ref: (of.dossier("c1"), of.ext_inherit("c1"), None) for ref in G.ext_refs(payload, self.root)}
        self.assertEqual(list(ext), ["o:c1"])
        led = Led()
        r, specs = G.gate_decision(payload, led.rows, led.fold(), NOW, ext, root=self.root, env=PROVE)
        self.assertEqual((r["kind"], kinds(specs)), ("superseded", ["declared"]), r)
        self.assertNotIn("read_error", json.dumps([r, specs]))
        r, specs = G.gate_decision(payload, led.rows, led.fold(), NOW, {}, root=self.root, env=PROVE)     # control: no map is the refusal
        self.assertEqual(r["kind"], "ext_ref", r)

    def test_the_dispatch_gate_passes_its_root_to_ext_refs(self):
        with open(os.path.join(HOOKS_DIR, "claim-dispatch-gate.py"), encoding="utf-8") as f:
            self.assertIn("G.ext_refs(payload, root)", f.read())


class TestLexicalPathGuard(Case):
    """The lexical check refuses what the resolved-path check alone would accept: a `..` that stays inside the tasks directory and a backslash."""

    def test_an_in_tree_dotdot_path_is_an_entry_refusal(self):
        self.write(TWO, rel=f"{TASK}/claims/main-a.yaml")
        r = self.refused(f"CLAIMS-YAML: {TASK}/../t1/claims/main-a.yaml", "entry")
        self.assertIn("without `..`", r["text"])

    def test_a_backslash_path_is_an_entry_refusal(self):
        self.write(TWO, rel=f"{TASK}\\claims\\main-a.yaml")
        r = self.refused(f"CLAIMS-YAML: {TASK}\\claims\\main-a.yaml", "entry")
        self.assertIn("without `..`", r["text"])


class TestHooksAcceptThePathPrompt(Case):
    """The gate, not main, reads the YAML: no hook that matches an `Agent` call denies a dispatcher prompt that names the path."""

    def run_hook(self, name, payload):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "CLAIM_GATE_PROVE")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        p = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, name)], input=json.dumps(payload).encode(),
                           capture_output=True, env=e, timeout=30, cwd=self.root)
        self.assertEqual(p.returncode, 0, p.stderr.decode())
        return p.stdout.decode()

    def test_dispatch_gate_registers_from_the_path_with_single_call_allow_and_stamps_yaml(self):
        rel = self.write(TWO)
        payload = {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Agent", "cwd": self.root,
                   "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}#cache-bounded"}}
        out = json.loads(self.run_hook("claim-dispatch-gate.py", payload))
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "allow", out)
        self.assertIn("c1", hso["updatedInput"]["prompt"])
        self.assertIn("cache-bounded -> c1 (REGISTERED)", hso["additionalContext"])
        rows = [r for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "declared"]
        self.assertEqual([(r["owner"], r["data"]["label"]) for r in rows], [("s1:main", "cache-bounded")])

    def test_no_other_agent_hook_and_no_integrity_guard_denies_the_prompt(self):
        rel = self.write(TWO)
        payload = {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Agent", "cwd": self.root,
                   "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}#cache-bounded"}}
        for name in ("claim-integrity-guard.py", "audit-recursion-guard.py", "claim-step-gate.py", "claim-pass-gate.py"):
            self.assertNotIn('"deny"', self.run_hook(name, payload), name)

    def test_t4_subdir_yaml_single_call_updated_input_stamps_claim_id_and_supports_supersedes_re_read_and_amend(self):
        import _claim_register as CR
        # Seed c1 as PASS so c2 can supersede it via `<task>/claims/plan-b1.yaml`
        now_t = time.time()
        L.append(self.root, "s1", "declared", "c1", "s1:main", {
            "label": "old-premise", "text": "Old premise text", "claim_kind": "design_premise",
            "critical": False, "irrev": False, "downstream": "implement",
            "evidence": ["src/a.py:1"], "evidence_hash": S.evidence_hashes(["src/a.py:1"], self.root),
        }, at=now_t - 20)
        L.append(self.root, "s1", "dispatched", "c1", "s1:main", {"round": 1}, at=now_t - 19)
        for s in ("r0", "r1", "r2"):
            L.append(self.root, "s1", "verdict", "c1", "s1:main", {"round": 1, "seat": s, "verdict": "CONFIRM", "prompt_ok": True, "revision": 1}, at=now_t - 18)

        rel = self.write(
            "claims:\n"
            "  - claim: New bounded cache premise replacing c1\n"
            "    label: new-bounded\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    supersedes: c1\n"
            "    reason_pass_wrong: src/a.py:1 capped at 4 not 8\n"
            "    evidence:\n"
            "      - src/a.py:1\n",
            rel=f"{TASK}/claims/main-b1.yaml",
        )
        payload = {"session_id": "s1", "tool_use_id": "t2", "tool_name": "Agent", "cwd": self.root,
                   "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}"}}
        out = json.loads(self.run_hook("claim-dispatch-gate.py", payload))
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "allow", out)
        self.assertIn('{"claim_id": "c2"}', hso["updatedInput"]["prompt"])
        self.assertIn("new-bounded -> c2", hso["additionalContext"])

        # Atomic YAML write-back stamped `claim_id: c2` and created no json id files
        with open(os.path.join(self.root, rel), encoding="utf-8") as fh:
            stamped = fh.read()
        self.assertIn("claim_id: c2", stamped)
        parsed_entries, probs = CR.yaml_entries(stamped)
        self.assertEqual(probs, [])
        self.assertEqual(parsed_entries[0]["claim_id"], "c2")
        self.assertEqual([f for f in os.listdir(os.path.join(self.root, TASK)) if f.endswith(".json") and f != "task.json"], [])
        self.assertEqual([f for f in os.listdir(os.path.join(self.root, TASK, "claims")) if f.endswith(".json") and f != "task.json"], [])
        declared_c2 = [r for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "declared" and r["claim_id"] == "c2"]
        self.assertEqual(len(declared_c2), 1)
        self.assertEqual(declared_c2[0]["data"]["label"], "new-bounded")

        # Idempotent retry on stamped YAML (`unchanged` with `REGISTERED` c2) still rewrites `updatedInput` cleanly!
        out_retry = json.loads(self.run_hook("claim-dispatch-gate.py", dict(payload, tool_use_id="t3")))
        hso_retry = out_retry["hookSpecificOutput"]
        self.assertEqual(hso_retry["permissionDecision"], "allow", out_retry)
        self.assertIn('{"claim_id": "c2"}', hso_retry["updatedInput"]["prompt"])

        # Nested `amendment: {reason, addresses}` on the stamped `supersedes` YAML amends cleanly without `exclusive` error!
        now_t2 = time.time()
        L.append(self.root, "s1", "dispatched", "c2", "s1:main", {"round": 1}, at=now_t2)
        for idx, s in enumerate(("r3", "r4", "r5"), start=1):
            L.append(self.root, "s1", "verdict", "c2", "s1:main", {
                "round": 1, "seat": s, "verdict": "REFUTE", "prompt_ok": True, "revision": 1, "reason": "bad cap",
                "finding": {"id": f"f{idx}", "scope": "core", "impact": "part", "cost": "S", "detail": "cap is 4"},
            }, at=now_t2 + 0.1)

        fid0 = F.fold(L.read_rows(self.root, "s1")[0], time.time()).dossier("c2")["revisions"][-1]["findings"][0]["id"]
        amended_yaml = stamped.replace(
            "New bounded cache premise replacing c1",
            "New bounded cache premise capped at 4 replacing c1",
        ) + (
            "    amendment:\n"
            "      reason: narrowed cap to 4 per reviewer finding\n"
            "      addresses:\n"
            f"        - {fid0}\n"
        )
        self.write(amended_yaml, rel=rel)
        out_amend = json.loads(self.run_hook("claim-dispatch-gate.py", dict(payload, tool_use_id="t4")))
        hso_amend = out_amend["hookSpecificOutput"]
        self.assertEqual(hso_amend["permissionDecision"], "allow", out_amend)
        self.assertIn('{"claim_id": "c2"}', hso_amend["updatedInput"]["prompt"])
        self.assertIn("new-bounded -> c2 (REGISTERED)", hso_amend["additionalContext"])

    def test_label_first_mixed_order_and_claim_id_first_yaml_entries_register_and_stamp_without_loss(self):
        import _claim_register as CR

        # 1. Mixed `- claim:` and `- label:` entries never merge or overwrite metadata
        mixed_rel = self.write(
            "claims:\n"
            "  - claim: \"First premise stays intact\"\n"
            "    label: first-slug\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    evidence:\n"
            "      - src/a.py:1\n"
            "  - label: second-slug\n"
            "    claim: \"Second premise starts with label\"\n"
            "    claim_kind: verification_result\n"
            "    criticality: critical\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: check\n"
            "    evidence:\n"
            "      - src/a.py:1\n",
            rel=f"{TASK}/claims/main-mixed.yaml",
        )
        payload = {"session_id": "s1", "tool_use_id": "tm1", "tool_name": "Agent", "cwd": self.root,
                   "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {mixed_rel}"}}
        out = json.loads(self.run_hook("claim-dispatch-gate.py", payload))
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "allow", out)
        rows = [r for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "declared"]
        self.assertEqual(
            [(r["claim_id"], r["data"]["label"], r["data"]["downstream"], r["data"]["claim_kind"]) for r in rows],
            [("c1", "first-slug", "implement", "design_premise"), ("c2", "second-slug", "check", "verification_result")],
        )
        with open(os.path.join(self.root, mixed_rel), encoding="utf-8") as fh:
            stamped = fh.read()
        stamped_entries, probs = CR.yaml_entries(stamped)
        self.assertEqual(probs, [])
        self.assertEqual([(e["label"], e["claim_id"], e["downstream_agent"]) for e in stamped_entries],
                         [("first-slug", "c1", "implement"), ("second-slug", "c2", "check")])

        # 2. `- claim_id:`-first entry: equal id is an idempotent no-op, differing id is refused (None), and `- evidence:`-first stamps cleanly
        cid_first = (
            "claims:\n"
            "  - claim_id: c1\n"
            "    label: first-slug\n"
            "    claim: \"Updated first premise\"\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    evidence:\n"
            "      - src/a.py:1\n"
        )
        restamped = CR.stamp_yaml_claim_ids(cid_first, {"first-slug": "c1"})
        self.assertIsNotNone(restamped)
        self.assertEqual(restamped.count("claim_id:"), 1)
        self.assertIn("- claim_id: c1", restamped)
        with tempfile.TemporaryDirectory() as hook_err_dir:
            hook_err_log = os.path.join(hook_err_dir, "hook-errors.jsonl")
            with mock.patch.dict(os.environ, {"LAIATH_HOOK_ERROR_LOG": hook_err_log}):
                self.assertIsNone(CR.stamp_yaml_claim_ids(cid_first, {"first-slug": "c9"}))
            with open(hook_err_log, encoding="utf-8") as fh:
                conflict_rows = [ln for ln in fh.read().splitlines() if "stamp-id-conflict" in ln]
            self.assertEqual(len(conflict_rows), 1)

        ev_first = (
            "claims:\n"
            "  - evidence:\n"
            "      - src/a.py:1\n"
            "    claim: \"Evidence-first premise\"\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
        )
        ev_pre, ev_pre_probs = CR.yaml_entries(ev_first)
        self.assertEqual(ev_pre_probs, [])
        ev_stamped = CR.stamp_yaml_claim_ids(ev_first, {ev_pre[0]["label"]: "c3"})
        self.assertIsNotNone(ev_stamped)
        ev_entries, ev_probs = CR.yaml_entries(ev_stamped)
        self.assertEqual(ev_probs, [])
        self.assertEqual((ev_entries[0]["claim_id"], ev_entries[0]["evidence"]), ("c3", ["src/a.py:1"]))

        # 3. Malformed sibling sequence item is rejected (never silently merged into preceding entry)
        bad_flow = self.write(
            "claims:\n"
            "  - claim: \"Valid first\"\n"
            "    label: first\n"
            "    claim_kind: other\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: none\n"
            "    evidence:\n"
            "      - src/a.py:1\n"
            "  - {claim: \"Flow second\"}\n",
            rel=f"{TASK}/claims/main-bad-flow.yaml",
        )
        self.refused(f"CLAIMS-YAML: {bad_flow}", "entry")


if __name__ == "__main__":
    unittest.main()
