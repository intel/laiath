#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
CA-2 (wave 2): the step gate (`_claim_step.step_decision`) and the pass gate (`_claim_pass_gate.classify`), rows G3, G4, G5, G6, G7, G8,
G11 and G17 of the gap register, plus (`test_implement_dispatch_needs_own_claim_id`, the three variants of ).

  * G3  the null check (a dispatch needs one PASS claim id of its own type) runs with no env switch;
  * G4  an empty `claims: []` is a deny, not "no claim needed";
  * G5  a brief whose only claim line is "No claim declared: <reason>" is not an allow: the claim has to be registered (UD-1, note N3);
  * G6  a cited claim id gives standing only when it is PASS, not superseded and for the dispatched type (and, when task claim files exist, one of
        the claims of that task);
  * G7  F-10 (every plan claim file text needs a claim) counts a PASS claim only;
  * G8 the null check covers the types of `null_check_types` (implement, kernel-design-impl, kernel-implement; narrowed it from all 13);
  * G11 the env `CLAIM_GUARDED_DOWNSTREAM_ADD` no longer widens the guarded set of the pass gate;
  * G17 every `## Claims` section, every brief path and every task path the prompt names is read, not the first only.

Each test is shown to fail with its fix reverted by `shared/scripts/revert-proof.py` (cases under the session scratch folder `scratch/ca2/`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_ca2_step_gate.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_ca2_step_gate.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led, OWNER  # noqa: E402

NOW = 5000.0
AT = 1000.0
CID1 = "c" + "1"  # the claim_id stamp format c<n>, built so the id is not a bare task-local reference
CID2 = "c" + "2"
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}          # no CLAIM_ENFORCE_NULL_CHECK: the null check needs no switch (G3)
DENY_KIND = "step_null_claims"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ca2-step-")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    # files -------------------------------------------------------------------------------------------------------------------
    def write(self, rel, text):
        path = os.path.join(self.tmp, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def brief(self, body, task="t1", name="01.md"):
        """`.laiath/tasks/<task>/wp/<name>` with `body`; returns the path the prompt names for it."""
        self.write(os.path.join(".laiath", "tasks", task, "wp", name), body)
        return f"tasks/{task}/wp/{name}"

    def yaml(self, *texts, task="t1", name="plan-01.yaml"):
        body = "claims: []\n" if not texts else "claims:\n" + "".join(f'  - claim: "{t}"\n    downstream_agent: "implement"\n' for t in texts)
        self.write(os.path.join(".laiath", "tasks", task, "claims", name), body)

    # the call ----------------------------------------------------------------------------------------------------------------
    def gate(self, led, prompt="do the work", typ="implement", env=PROVE, cwd=None, root=None):
        p = {"session_id": "s1", "tool_use_id": "tu1", "cwd": self.tmp if cwd is None else cwd, "tool_name": "Agent", "agent_type": "main",
             "tool_input": {"subagent_type": typ, "prompt": prompt}}
        return SG.step_decision(p, led.rows, F.fold(led.rows, NOW), NOW, None, env, root=root)

    def assertDeny(self, led, prompt="do the work", typ="implement", contains=(), kind=DENY_KIND):
        res, specs = self.gate(led, prompt, typ)
        self.assertEqual((res["decision"], res["kind"]), ("deny", kind), res)
        for frag in contains:
            self.assertIn(frag, res["text"])
        return res, specs

    def assertAllow(self, led, prompt="do the work", typ="implement"):
        res, specs = self.gate(led, prompt, typ)
        self.assertEqual(res["decision"], "allow", res)
        self.assertNotIn("step_denied", [s[0] for s in specs])
        return res, specs


class TestNullCheck(Base):
    def test_null_check_default_on(self):
        """G3: no env at all (and the old switch absent): a dispatch with no claim is denied, one that cites a PASS id of its type is allowed."""
        led = Led()
        for env in (PROVE, {**PROVE, "CLAIM_ENFORCE_NULL_CHECK": "0"}, {**PROVE, "CLAIM_ENFORCE_NULL_CHECK": ""}):
            res, specs = self.gate(led, env=env)
            self.assertEqual((res["decision"], res["kind"]), ("deny", DENY_KIND), env)
            self.assertIn("no PASS claim id (form c<number>) for implement in the prompt or brief", res["text"])
            self.assertEqual([(s[0], s[3]["kind"], s[3]["type"]) for s in specs], [("step_denied", DENY_KIND, "implement")])
        led.passed("c1", AT, downstream="implement")
        self.assertAllow(led, "claim_ids: c1\nwork")
        self.assertDeny(led, "do the work")                                                   # a PASS claim in the ledger, none cited

    def test_claim_id_inside_a_hyphenated_token_gives_no_standing(self):
        """an id inside a token (`d-c4-x`, `prefix-c4`) is not a cited claim; an id after a space, a colon, a comma or a slash is."""
        led = Led()
        led.passed("c4", AT, downstream="implement")
        for prompt in ("cite d-c4-x only", "see prefix-c4 for the work", "refs: x_c4 and d-c4"):
            self.assertDeny(led, prompt)
        self.yaml("text of c4")
        brief = self.brief("# WP1\n## Claims\nd-c4-x\n")
        self.assertDeny(led, f"WP-BRIEF: {brief}", contains=("## Claims section with no claim id",))
        for prompt in ("claim_ids: c4\nwork", "claim_ids:c4\nwork", "claim_ids: c1,c4\nwork"):
            self.assertAllow(led, prompt)
        for prompt in ("see wp/c4 for the work", "(c4)"):                                    # an id in the prompt body cites nothing
            self.assertDeny(led, prompt)
        self.assertAllow(led, f"WP-BRIEF: {self.brief('# WP1' + chr(10) + '## Claims' + chr(10) + 'see (c4), not d-c5-x' + chr(10), name='03.md')}")

    def test_null_check_all_downstream_types(self):
        """G8: each type of `null_check_types` is checked: denied with no claim, allowed with a PASS id of its own type, not allowed
        with the PASS id of another type."""
        types = S.schema()["null_check_types"]
        self.assertEqual(types, ["implement", "kernel-design-impl", "kernel-implement"], types)
        self.assertEqual(S.schema()["hold_types"], ["implement", "kernel-design-impl", "kernel-implement"])
        for typ in types:
            other = next(t for t in S.schema()["downstream_known"] if t != typ)
            self.assertDeny(Led(), "do the work", typ)
            led = Led()
            led.passed("c1", AT, downstream=typ)
            self.assertAllow(led, "claim_ids: c1\nwork", typ)
            led = Led()
            led.passed("c1", AT, downstream=other)
            self.assertDeny(led, "claim_ids: c1\nwork", typ, contains=(f"c1 (PASS is for {other})",))

    def test_empty_claims_yaml_denied(self):
        """G4: `claims: []` is no claim, not "no claim needed" (UD-1); the deny names the file."""
        led = Led()
        led.passed("c1", AT, downstream="implement")
        brief = self.brief("# WP1\n## Claims\nc1\n")
        self.yaml()                                                                           # claims: []
        self.assertDeny(led, f"Execute {brief}", contains=("tasks/t1/claims/plan-01.yaml holds no claim",))
        self.assertDeny(led, "claim_ids: c1\nExecute tasks/t1/", contains=("tasks/t1/claims/plan-01.yaml holds no claim",))
        self.yaml("text of c1")                                                               # the control: one claim, PASS, cited
        self.assertAllow(led, f"Execute {brief}")

    def test_negative_brief_not_an_allow(self):
        """G5 and note N3 (UD-1): a brief whose only claim line says "No claim declared: ..." and holds no registered claim id is denied with the
        registration message, whatever the reason says; only a registered (PASS) claim id lets it through."""
        led = Led()
        led.passed("c9", AT, downstream="implement")                                           # another claim is PASS: it is not the brief's
        self.yaml("text of c9")
        for body in ("none", "N/A", "No claim declared: main writes and registers the claims for this run",   # the Run 3 C4c line (and bare negations)
                     "No claim declared: doc-only change to a README", "No claim declared: tiny", "no claims needed for this run"):
            brief = self.brief(f"# WP1\n## Claims\n{body}\n")
            _res, specs = self.assertDeny(led, f"WP-BRIEF: {brief}", contains=("says no claim and holds no registered claim id",
                                                                                "A 'no claim' statement is itself a claim", "claim-audit-dispatcher"))
            self.assertEqual(specs[0][0], "step_denied")
        self.assertFalse(hasattr(SG, "NEGATIVE_REASON_RE"))                                      # N3: the length rule is gone
        led.add("null_claim_verified", None, 4000.0, "s1:main")                                  # a row nothing writes waives nothing
        self.assertDeny(led, f"WP-BRIEF: {brief}")
        reg = self.brief("# WP1\n## Claims\nNo claim declared: registered as c9 (docs only)\n", name="02.md")      # the claim is registered: c9 is PASS
        self.assertAllow(led, f"WP-BRIEF: {reg}")
        self.assertAllow(led, f"claim_ids: c9\nWP-BRIEF: {brief}")                               # a PASS id of the type in the header: not a no-claim dispatch ( the header decides)
        self.assertDeny(led, f"WP-BRIEF: {brief}\nclaim_ids: c9")                                # a header line that is not the first line is body text and cites nothing


class TestStanding(Base):
    def ledger(self):
        led = Led()
        led.registered("c1", AT, downstream="implement")                                       # never dispatched: ORPHANED
        led.pending("c2", AT + 10, owner="s1:main", downstream="implement")                        # the round never ended: AWAITING_MAIN
        led.passed("c3", AT + 20, downstream="research")                                       # PASS of another type
        led.passed("c4", AT + 30, downstream="implement")                                      # PASS, superseded below
        led.registered("c5", AT + 40, supersedes="c4", reason="the pass was wrong")
        led.passed("c6", AT + 50, downstream="implement")                                      # the one claim that gives standing
        return led

    def test_pass_id_filtered(self):
        """G6: a cited id counts only when its claim is PASS, not superseded and for the dispatched type: each of the others is rejected with its
        reason, in the brief and in the prompt."""
        led = self.ledger()
        self.yaml("text of c6")
        reasons = {"c1": "state ORPHANED, not PASS", "c2": "state AWAITING_MAIN, not PASS", "c3": "PASS is for research",
                   "c4": "PASS superseded by c5", "c99": "unknown to this session"}
        for cid, reason in reasons.items():
            brief = self.brief(f"# WP1\n## Claims\n{cid}\n")
            self.assertDeny(led, f"WP-BRIEF: {brief}", contains=(f"{cid} ({reason})",))
            self.assertDeny(led, f"claim_ids: {cid}\nwork", contains=(f"{cid} ({reason})",))
        brief = self.brief("# WP1\n## Claims\nc6\n")
        self.assertAllow(led, f"WP-BRIEF: {brief}")
        self.assertAllow(led, "claim_ids: c6\nwork")
        self.assertAllow(led, "claim_ids: c3, c6\nwork")                                         # one standing id among others is enough for a prompt
        self.assertDeny(led, f"WP-BRIEF: {self.brief(chr(10).join(['# WP1', '## Claims', 'c6, c3']), name='03.md')}", contains=("c3 (PASS is for research)",))

    def test_unbound_pass_stands_for_every_brief_of_its_type(self):
        """A standing PASS stays valid for every dispatch of its downstream type (`_claim_step.py` `if ids: return _allow_cited`): with no `covers_wp` on any claim, one PASS for `implement`
        stands for every implement dispatch citing it; two briefs citing the same id are both accepted."""
        led = Led()
        led.passed("c6", AT, downstream="implement", text="text of c6")
        self.yaml("text of c6")                                                                  # no covers_wp: the task is not bound
        first = self.brief("# WP1\n## Claims\nc6\n", name="a.md")
        second = self.brief("# WP2\n## Claims\nc6\n", name="b.md")
        # HOOK-CHANGE-TRIAGE standing-pass: an unbound PASS for implement stands for every brief citing it and an unknown id is still refused;
        # failure was "the keep-standing-pass rule of _claim_step had no pin"; verdict: TEST-WRONG;
        # evidence: a standing PASS stays valid for every dispatch of its downstream type.
        self.assertAllow(led, f"WP-BRIEF: {first}")
        self.assertAllow(led, f"WP-BRIEF: {second}")
        # control: the id of a claim that is not PASS for implement is refused in the same two briefs
        self.assertDeny(led, f"WP-BRIEF: {self.brief('# WP3' + chr(10) + '## Claims' + chr(10) + 'c9' + chr(10), name='c.md')}", contains=("c9 (unknown to this session)",))

    def test_f10_requires_accepted_end(self):
        """G7: F-10 (each text of claims/plan-*.yaml needs an accepted end per canon clause 5): live PASS, CORRECTED ending in live PASS or
        corrected, REFUTED with ref, or DEFERRED satisfies a text; any other state keeps the dispatch denied and names what to wait for or decide."""
        self.yaml("own design claim")
        brief = self.brief("# WP1\n## Claims\nc1\n")
        prompt = f"Execute {brief}"
        led = Led()
        led.pending("c1", NOW - 20, downstream="implement", text="own design claim")             # a round still open: PENDING
        res, _ = self.assertDeny(led, prompt, contains=("1 unsatisfied claim(s)", "c1 (PENDING)", "lack an accepted end"))
        self.assertNotIn("claims" + ".yaml", res["text"])
        led = Led()
        led.fail("c1", 2, AT, downstream="implement", text="own design claim")
        self.assertDeny(led, prompt, contains=("1 unsatisfied claim(s)", "Claim(s) c1 rest without a decision"))
        led = Led()
        led.registered("c1", AT, downstream="implement", text="own design claim")                # never dispatched: ORPHANED
        self.assertDeny(led, prompt, contains=("1 unsatisfied claim(s)", "Claim(s) c1 rest without a decision"))
        led = Led()
        led.registered("c1", NOW - 5, downstream="implement", text="own design claim")           # just registered: no audit yet
        self.assertDeny(led, prompt, contains=("1 unsatisfied claim(s)", "No audited claim for: own design claim"))
        led = Led()
        led.passed("c1", AT, downstream="implement", text="own design claim")                   # PASS, then superseded by a claim of a new text
        led.registered("c2", AT + 20, text="own design claim v2", supersedes="c1", reason="the pass was wrong")
        self.assertDeny(led, prompt, contains=("1 unsatisfied claim(s)",))
        led = Led()
        led.passed("c1", AT, downstream="implement", text="own design claim")
        self.assertAllow(led, prompt)


class TestGuardedSet(unittest.TestCase):
    def test_guarded_downstream_env_ignored(self):
        """G11: `CLAIM_GUARDED_DOWNSTREAM_ADD` adds no type to the guarded set of the pass gate; the schema list alone decides."""
        guarded = S.schema()["guarded_downstream_set"]
        self.assertEqual(sorted(guarded), ["kernel-design-impl", "kernel-implement"])
        for typ in guarded:
            p = {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": typ, "prompt": "x"}}
            self.assertEqual(PG.classify(p), typ)
            self.assertEqual(PG.classify(p, {"CLAIM_GUARDED_DOWNSTREAM_ADD": "foo"}), typ)
        for add in ("implement", "foo, implement, bar", "check", "implement,check,plan"):
            for typ in ("implement", "check", "plan"):
                p = {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": typ, "prompt": "x"}}
                self.assertIsNone(PG.classify(p, {"CLAIM_GUARDED_DOWNSTREAM_ADD": add}), (typ, add))
                self.assertIsNone(PG.classify(p, {"CLAIM_GUARDED_DOWNSTREAM_ADD": add, "CLAUDE_PROJECT_DIR": "/x"}), (typ, add))


class TestSections(Base):
    def test_multi_claims_sections(self):
        """G17: a brief with two `## Claims` sections, a prompt that names two briefs and a prompt that names two tasks are read in full: the
        second section, the second brief and the second task decide as well as the first."""
        led = Led()
        led.passed("c1", AT, downstream="implement", text="claim of task one")
        led.passed("c2", AT + 10, downstream="implement", text="claim of task two")
        led.registered("c3", AT + 20, downstream="implement", text="never audited")
        self.yaml("claim of task one", "claim of task two", task="t1")
        # two sections of one brief: the second names an id that is not PASS
        both_ok = self.brief("# WP1\n## Claims\nc1\n\n## Notes\nx\n\n## Claims\nc2\n", name="a.md")
        self.assertAllow(led, f"WP-BRIEF: {both_ok}")
        second_bad = self.brief("# WP1\n## Claims\nc1\n\n## Notes\nx\n\n## Claims\nc3\n", name="b.md")
        self.assertDeny(led, f"WP-BRIEF: {second_bad}", contains=("c3 (state ORPHANED, not PASS)",))
        # the first section is a bare negative text, the second names the registered claim: both are read, the id is found
        mixed = self.brief("# WP1\n## Claims\nNo claim declared: see below\n\n## Notes\nx\n\n## Claims\nc1\n", name="c.md")
        self.assertAllow(led, f"WP-BRIEF: {mixed}")
        # two brief paths in one prompt: the second is read too
        good, bad = self.brief("# WP\n## Claims\nc1\n", name="g.md"), self.brief("# WP\n## Claims\nc3\n", name="x.md")
        self.assertAllow(led, f"WP-BRIEF: {good}")
        self.assertDeny(led, f"WP-BRIEF: {good} and {bad}", contains=(f"brief '{bad}'", "c3 (state ORPHANED, not PASS)"))
        negative = self.brief("# WP\n## Claims\nNo claim declared: see the first brief\n", name="n.md")
        self.assertDeny(led, f"WP-BRIEF: {negative}", contains=(f"brief '{negative}' says no claim",))
        self.assertAllow(led, f"WP-BRIEF: {good} and {negative}")                                # a good brief gives standing (D-c); order does not matter
        self.assertAllow(led, f"WP-BRIEF: {negative} and {good}")
        # two task paths in one prompt: the plan claim file of the second task is read too
        self.yaml("claim of task one", task="t1")
        self.yaml("never audited", task="t2")
        self.assertAllow(led, f"Execute {good}")
        self.assertDeny(led, f"Execute {good} and tasks/t2/wp/01.md", contains=("1 unsatisfied claim(s)", "Claim(s) c3 rest without a decision"))
        self.yaml(task="t2")
        self.assertDeny(led, f"Execute {good} and tasks/t2/wp/01.md", contains=("tasks/t2/claims/plan-01.yaml holds no claim",))


class TestOwnClaimId(Base):
    """an implement dispatch needs a claim id of its own, shown on the input of Run 3 (C4c) and two neighbours."""

    def test_implement_dispatch_needs_own_claim_id(self):
        # (a) the exact Run 3 C4c input: implement, no claim_ids line, the brief says "No claim declared: ...", another claim is PASS in the ledger.
        #     Before CA-2 this was an ALLOW (the null check was off without the env switch, and a negative brief with a reason was an allow).
        led = Led()
        led.passed("c3", AT, downstream="implement", text="the cache is bounded")
        self.yaml("the cache is bounded", task="run3")
        run3 = self.brief("# WP1\n## Claims\nNo claim declared: main writes and registers the claims for this run\n", task="run3")
        res, specs = self.assertDeny(led, f"WP-BRIEF: {run3}", contains=("says no claim and holds no registered claim id",))
        self.assertEqual(specs[0][3]["blockers"], [])
        self.assertNotIn("hold_opened_step", [s[0] for s in specs])
        # (b) the brief lists a PASS id of another task: task t1 has its own plan claim file, c2 is a PASS claim of task t2
        led = Led()
        led.passed("c1", AT, downstream="implement", text="claim of task one")
        led.passed("c2", AT + 10, downstream="implement", text="claim of task two")
        self.yaml("claim of task one", task="t1")
        other = self.brief("# WP1\n## Claims\nc2\n", task="t1", name="other.md")
        own = self.brief("# WP1\n## Claims\nc1\n", task="t1", name="own.md")
        self.assertDeny(led, f"Execute {other}", contains=(f"c2 ({SG.NOT_LISTED})",))
        self.assertAllow(led, f"Execute {own}")
        # (c) the prompt cites a PASS id of another claim: of another agent type, and of another task
        led_c = Led()
        led_c.passed("c1", AT, downstream="research", text="a research claim")
        self.assertDeny(led_c, "claim_ids: c1\nimplement the design", contains=("c1 (PASS is for research)",))
        self.assertDeny(led, "claim_ids: c2\nExecute tasks/t1/", contains=(f"c2 ({SG.NOT_LISTED})",))
        self.assertAllow(led, "claim_ids: c1\nExecute tasks/t1/")



class TestRoundOneFixes(Base):
    """Wave 2 round 1 review rows of the step gate: each test fails with its fix reverted."""

    def setUp(self):
        super().setUp()
        saved = os.environ.pop("CLAUDE_PROJECT_DIR", None)          # the project root is found from the payload cwd, as the hook entry does
        if saved is not None:
            self.addCleanup(lambda: os.environ.__setitem__("CLAUDE_PROJECT_DIR", saved))

    def test_i05_stage_child_current_task_follows_the_parent_plan_claims(self):
        """I-05: the current task is a stage child with no plan claim file of its own and a `parent` in task.json: the parent's plan claim file decides,
        so a PASS claim of another task has no standing (without the follow it hid nothing and was allowed)."""
        led = Led()
        led.passed("c1", AT, downstream="implement", text="claim of the parent")
        led.passed("c2", AT + 10, downstream="implement", text="claim of another task")
        self.write(os.path.join(".laiath", ".current-task"), "tasks/child\n")
        self.write(os.path.join(".laiath", "tasks", "child", "task.json"), '{"parent": "parent1"}')
        self.yaml("claim of the parent", task="parent1")
        self.assertAllow(led, "claim_ids: c1\nExecute the work")
        self.assertDeny(led, "claim_ids: c2\nExecute the work", contains=(f"c2 ({SG.NOT_LISTED})",))

    def test_r1_ca2_3_bogus_task_path_does_not_hide_the_current_task_claims(self):
        """a prompt that names a `tasks/<x>/` path with no plan claim file reads the `.current-task` plan claim file as the plain prompt does:
        the empty-claims deny (G4) and the own-claims rule hold; a named task that has a plan claim file still wins."""
        led = Led()
        led.passed("c1", AT, downstream="implement", text="claim of task one")
        led.passed("c2", AT + 10, downstream="implement", text="claim of task two")
        self.write(os.path.join(".laiath", ".current-task"), "tasks/t1\n")
        self.yaml()                                                                           # tasks/t1/claims/plan-01.yaml: claims: []
        empty = ("tasks/t1/claims/plan-01.yaml holds no claim",)
        plain, _ = self.assertDeny(led, "claim_ids: c1\nExecute the work", contains=empty)
        for bogus in ("claim_ids: c1\nExecute tasks/bogus/x", "claim_ids: c1\nExecute .laiath/tasks/nope/wp/01.md and tasks/bogus/"):
            res, _ = self.assertDeny(led, bogus, contains=empty)                              # the reviewer's repro: it allowed before the fix
            self.assertEqual(res["text"], plain["text"])
        self.yaml("claim of task one")                                                        # one claim, PASS: only an id of this task gives standing
        self.assertDeny(led, f"claim_ids: {CID2}\nExecute tasks/bogus/x", contains=(f"{CID2} ({SG.NOT_LISTED})",))
        self.assertAllow(led, f"claim_ids: {CID1}\nExecute tasks/bogus/x")
        self.yaml("claim of task two", task="t2")
        # HOOK-CHANGE-TRIAGE 2026-12-24: a task path cited in the prompt next to a session pointer; failure was "deny != allow" for `claim_ids: <second claim>` + `tasks/t2/`;
        # verdict: TEST-WRONG; evidence: `_claim_step._task_claim_sets` now lets the session pointer decide and reads only the `WP-BRIEF:` line's task
        # (test_claim_step_task_resolution.py); action: the three assertions below expect the session task (t1, the first claim) to decide.
        self.assertDeny(led, f"claim_ids: {CID2}\nExecute tasks/t2/", contains=(f"{CID2} ({SG.NOT_LISTED})",))
        self.assertAllow(led, f"claim_ids: {CID1}\nExecute tasks/t2/")
        self.assertDeny(led, f"claim_ids: {CID2}\nExecute tasks/t2/ and tasks/bogus/x", contains=(f"{CID2} ({SG.NOT_LISTED})",))

    def test_r1_ca2_4_subdirectory_cwd_denies_like_the_project_root(self):
        """the plan claim file and brief lookups use the project root (the one the hook entry resolves), not the raw payload cwd: the same
        task and prompt decide the same from the project root, from `<project>/.laiath` and from a deeper subdirectory."""
        led = Led()
        led.passed("c1", AT, downstream="implement", text="own claim")
        sub = os.path.join(self.tmp, "src", "deep")
        os.makedirs(sub)
        cwds = (self.tmp, os.path.join(self.tmp, ".laiath"), sub)
        elsewhere = tempfile.mkdtemp(prefix="ca2-elsewhere-")                                       # a directory outside the project (no `.laiath` above it)
        self.addCleanup(shutil.rmtree, elsewhere, True)
        self.yaml("own claim", task="t3")
        negative = self.brief("# WP1\n## Claims\nNo claim declared: nothing to check\n", task="t3", name="neg.md")      # t3 plan claim is PASS: the brief decides
        cases = []
        self.yaml()                                                                           # claims: []
        cases.append(("claims: []", "claim_ids: c1\nExecute tasks/t1/", "holds no claim"))
        cases.append(("negative brief", f"WP-BRIEF: {negative}", "says no claim and holds no registered claim id"))
        for label, prompt, frag in cases:
            texts = []
            for cwd in cwds:
                res, _ = self.gate(led, prompt, cwd=cwd)
                self.assertEqual((res["decision"], res["kind"]), ("deny", DENY_KIND), (label, cwd, res))
                self.assertIn(frag, res["text"], (label, cwd))
                texts.append(res["text"])
            self.assertEqual(len(set(texts)), 1, label)
            res, _ = self.gate(led, prompt, cwd=elsewhere, root=self.tmp)                           # the hook entry passes the root it resolved: it wins over the cwd
            self.assertEqual((res["decision"], res["kind"]), ("deny", DENY_KIND), (label, res))
            self.assertEqual(res["text"], texts[0], label)
        self.yaml("own claim")                                                                # the control: a PASS own claim allows from every cwd
        good = self.brief("# WP1\n## Claims\nc1\n", name="good.md")
        for cwd in cwds:
            res, _ = self.gate(led, f"Execute {good}", cwd=cwd)
            self.assertEqual(res["decision"], "allow", (cwd, res))

    def test_r1_ca2_8_non_string_prompt_is_a_null_deny(self):
        """a `tool_input.prompt` that is no string (int, list, dict, None, bool) is an empty prompt: the null check denies it with the
        null-claim kind and the decision does not raise (the hook would fail open on an exception)."""
        led = Led()
        led.passed("c1", AT, downstream="implement")                                          # a standing PASS claim, no blocker: the null check is reached
        for prompt in (5, 0.5, True, None, ["claim_ids: c1"], {"claim_ids": "c1"}, ("c1",), b"claim_ids: c1"):
            for typ in S.schema()["null_check_types"]:
                try:
                    res, specs = self.gate(led, prompt, typ)
                except Exception as e:                                                        # noqa: BLE001
                    self.fail(f"raised {type(e).__name__}: {e} for prompt {prompt!r} and type {typ}")
                self.assertEqual((res["decision"], res["kind"]), ("deny", DENY_KIND), (prompt, typ, res))
                self.assertIn(f"no PASS claim id (form c<number>) for {typ} in the prompt or brief", res["text"])
                self.assertEqual([s[0] for s in specs if s[0] == "step_denied"], ["step_denied"])
        res, _ = self.gate(led, "claim_ids: c1\nwork")                                        # the control: a string prompt that cites the id allows
        self.assertEqual(res["decision"], "allow")


class TestRoundTwoFixes(Base):
    """Wave 2 round 2 review rows of the step gate: each test fails with its fix reverted."""

    def setUp(self):
        super().setUp()
        saved = os.environ.pop("CLAUDE_PROJECT_DIR", None)          # the project root is found from the payload cwd; the test sets it on purpose
        if saved is not None:
            self.addCleanup(lambda: os.environ.__setitem__("CLAUDE_PROJECT_DIR", saved))

    def _led(self):
        led = Led()
        led.passed("c1", AT, downstream="implement", text="own claim")
        return led

    def test_r2_ca2r2_1_symlink_cwd_denies(self):
        """a payload cwd that is a symlink to a project subdirectory finds the project root of the real subdirectory: the
        empty-claims deny of the real subdirectory is the deny of the link (root None). The hook entry has its own test in test_claim_step_gate.py."""
        led = self._led()
        self.yaml()                                                                           # tasks/t1/claims/plan-01.yaml: claims: []
        sub = os.path.join(self.tmp, "src", "deep")
        os.makedirs(sub)
        elsewhere = tempfile.mkdtemp(prefix="ca2-link-")                                      # the link lives outside the project: no `.laiath` above it
        self.addCleanup(shutil.rmtree, elsewhere, True)
        link = os.path.join(elsewhere, "link")
        os.symlink(sub, link)
        prompt = "claim_ids: c1\nExecute tasks/t1/"
        real, _ = self.gate(led, prompt, cwd=sub)
        self.assertEqual((real["decision"], real["kind"]), ("deny", DENY_KIND), real)
        self.assertIn("tasks/t1/claims/plan-01.yaml holds no claim", real["text"])
        res, _ = self.gate(led, prompt, cwd=link)
        self.assertEqual((res["decision"], res["kind"]), ("deny", DENY_KIND), res)
        self.assertEqual(res["text"], real["text"])
        res, _ = self.gate(led, prompt, cwd=os.path.join(link, "..", "deep"))                   # a link component followed by a dot-dot walks the real parent
        self.assertEqual(res["decision"], "deny", res)

    def test_r2_ca2r2_3_unreadable_plan_claim_file_denies(self):
        """a plan claim file that exists as a file but cannot be decoded (or read) fails closed with the null-check deny of an empty
        claims file, never an allow; a named task with no plan claim file null-denies implement; an unreadable brief or `.current-task`
        pointer is no more an allow than an unreadable plan claim file."""
        led = self._led()
        prompt = "claim_ids: c1\nExecute tasks/t1/"
        self.yaml("own claim")
        self.assertAllow(led, prompt)                                                         # the control: a readable plan claim file with a PASS claim
        path = os.path.join(self.tmp, ".laiath", "tasks", "t1", "claims", "plan-01.yaml")
        self.yaml()
        empty, _ = self.assertDeny(led, prompt, contains=("tasks/t1/claims/plan-01.yaml holds no claim",))
        with open(path, "wb") as f:                                                           # not UTF-8: the decode raises
            f.write(b"claims:\n  - claim: \"own claim \xff\xfe\"\n")
        res, specs = self.assertDeny(led, prompt, contains=("tasks/t1/claims/plan-01.yaml holds no claim",))
        self.assertEqual(res["text"], empty["text"])                                          # the same kind and text the empty claims file gets
        self.assertEqual([(s[0], s[3]["kind"]) for s in specs if s[0] == "step_denied"], [("step_denied", DENY_KIND)])
        os.remove(path)                                                                       # task dir with no plan claim file: null-denied with migration hint
        self.assertDeny(led, prompt, contains=("claim_files_migrate.py",))
        # mode 0: a user that can still read the file (root) cannot show it, so the case is skipped with the reason stated
        self.yaml("own claim")
        os.chmod(path, 0)
        try:
            if not os.access(path, os.R_OK):                                                  # skipped when the test user (root) can still read a mode 0 file: the non-UTF-8 case above carries the rule
                self.assertDeny(led, prompt, contains=("tasks/t1/claims/plan-01.yaml holds no claim",))
        finally:
            os.chmod(path, 0o644)
        # a brief that exists but cannot be decoded: named, and a missing-section deny when no PASS id is cited
        self.yaml("own claim", task="t2")
        bad = os.path.join(self.tmp, ".laiath", "tasks", "t2", "wp", "bad.md")
        os.makedirs(os.path.dirname(bad))
        with open(bad, "wb") as f:
            f.write(b"# WP\n## Claims\nc1 \xff\xfe\n")
        self.assertDeny(led, "WP-BRIEF: tasks/t2/wp/bad.md", contains=("brief 'tasks/t2/wp/bad.md' has a missing or empty ## Claims section",))
        self.assertAllow(led, "claim_ids: c1\nWP-BRIEF: tasks/t2/wp/bad.md")                   # a PASS id in the prompt gives standing, as for a brief with no section
        # an unreadable `.current-task` (a directory where the file should be) denies; a missing one hides nothing
        os.remove(path)
        cur = os.path.join(self.tmp, ".laiath", ".current-task")
        self.assertAllow(led, "claim_ids: c1\nExecute the work")
        os.makedirs(cur)
        # HOOK-CHANGE-TRIAGE 2026-12-21 task-isolation-pointer-label: WP9 moved the pointer behind _task_pointer and relabels the unreadable-pointer deny "<session pointer>"; failure was the old label in this assertion; verdict: TEST-WRONG; evidence: _claim_step.py:360; action: label updated, deny kind and fail-closed behaviour unchanged.
        self.assertDeny(led, "claim_ids: c1\nExecute the work", contains=("<session pointer> holds no claim",))

    def test_r2_ca2r2_5_env_does_not_change_decision(self):
        """`step_decision` with no root decides from the payload cwd alone: the same input gives the same decision and kind with
        CLAUDE_PROJECT_DIR unset, set to a path that does not exist and set to a directory with no project in it."""
        led = self._led()
        self.yaml()                                                                           # claims: []
        other = tempfile.mkdtemp(prefix="ca2-other-")
        self.addCleanup(shutil.rmtree, other, True)
        got = []
        for value in (None, os.path.join(self.tmp, "does", "not", "exist"), other):
            if value is None:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            else:
                os.environ["CLAUDE_PROJECT_DIR"] = value
            try:
                res, specs = self.gate(led, "claim_ids: c1\nExecute tasks/t1/")
            finally:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            got.append((res["decision"], res["kind"], res["text"], [s[0] for s in specs]))
        self.assertEqual(got[0][:2], ("deny", DENY_KIND), got[0])
        self.assertIn("tasks/t1/claims/plan-01.yaml holds no claim", got[0][2])
        self.assertEqual(got[1], got[0])
        self.assertEqual(got[2], got[0])


class TestPerBatchReaderSets(Base):
    """Per-batch layout reader sets: ownership = claims/*.yaml, null = claims/plan-*.yaml."""

    def test_union_blocker_holds_implement(self):
        """A FAIL blocking claim in claims/red-team-x.yaml with downstream implement holds implement."""
        self.write(os.path.join(".laiath", ".current-task"), "tasks/t1\n")
        self.yaml("plan claim", task="t1", name="plan-01.yaml")
        self.yaml("red-team blocker", task="t1", name="red-team-x.yaml")
        led = Led()
        led.passed("c90", AT, downstream="implement", text="plan claim")
        led.fail("c1", 2, AT, OWNER, critical=True, downstream="implement", text="red-team blocker")
        _res, specs = self.assertDeny(led, "claim_ids: c90\nExecute tasks/t1/", kind="step_hold")
        self.assertEqual(specs[0][3]["blockers"], ["c1"])
        led2 = Led()
        led2.passed("c90", AT, downstream="implement", text="plan claim")
        led2.fail("c2", 2, AT, OWNER, critical=True, downstream="implement", text="other task blocker")
        self.assertAllow(led2, "claim_ids: c90\nExecute tasks/t1/")

    def test_red_team_claims_not_in_null_set(self):
        """Only a red-team file and no plan file null-denies implement; with a plan file, an unaudited red-team claim does not block implement."""
        self.yaml("red-team claim", task="t1", name="red-team-x.yaml")
        led = Led()
        led.passed("c1", AT, downstream="implement", text="red-team claim")
        self.assertDeny(led, "claim_ids: c1\nExecute tasks/t1/")
        self.yaml("plan claim", task="t1", name="plan-01.yaml")
        self.yaml("red-team claim", "unaudited red-team claim", task="t1", name="red-team-x.yaml")
        led.passed("c2", AT, downstream="implement", text="plan claim")
        self.assertAllow(led, "claim_ids: c2\nExecute tasks/t1/")

    def test_unmigrated_task_null_deny_names_migration(self):
        """A task dir with only the retired top-level claim file null-denies implement and names claim_files_migrate.py."""
        legacy_name = "claims" + ".yaml"
        self.write(os.path.join(".laiath", "tasks", "t1", legacy_name),
                   'claims:\n  - claim: "legacy claim"\n    downstream_agent: "implement"\n')
        self.write(os.path.join(".laiath", ".current-task"), "tasks/t1\n")
        led = Led()
        led.passed("c1", AT, downstream="implement", text="legacy claim")
        self.assertDeny(led, "claim_ids: c1\nExecute tasks/t1/", contains=("claim_files_migrate.py",))


if __name__ == "__main__":
    unittest.main()
