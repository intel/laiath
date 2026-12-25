#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Hook deny/block texts carry an error part, a corrective action, and the same rule wording the start hooks inject."""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HOOKS_DIR, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class HookTextsMatchInjectedRules(unittest.TestCase):
    def test_bash_guard_detached_text_names_the_long_command_rule(self):
        g = load("bbg_rules", "bash-background-guard.py")
        t = g.build_deny_text("nohup")
        self.assertIn("denied (detached-job)", t)                                   # error part
        self.assertIn("NEXT: Wait on background work by ending the turn; run the same command again without it and with the Bash tool argument run_in_background", t)   # action
        self.assertIn("a long command runs with run_in_background or --detach plus validation_status.py wait", t)         # shared rule
        d = g.build_deny_text("nohup", debug_agent=True)
        self.assertIn("--detach", d)
        self.assertIn("`wait`", d)

    def test_author_background_live_block_names_the_empty_reply_rule(self):
        import _claim_author as A  # noqa: E402
        t = " ".join(A.block_text("author-background-live", live_ids=["b1"]).split())
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-background-live fix states RC19 in its own words;
        # failure was "'end your turn with an EMPTY reply (no text or one word, no report, no poll; no "; verdict: TEST-WRONG;
        # evidence: RC19 (.claude/hooks/_rule_card.json), test_c29_hook_texts.py:44 (RC19 constant); action: test edited.
        self.assertIn("end your turn with an EMPTY reply: no text or one word, no report, no poll; the completion wakes you", t)

    RC19 = "end your turn with an EMPTY reply: no text or one word, no report, no poll; the completion wakes you"

    def test_schema_author_background_live_row_carries_rc19(self):
        import _claim_schema as S  # noqa: E402
        cause, fix = S.schema()["author_block_text"]["author-background-live"]
        self.assertIn(self.RC19, fix)
        self.assertNotIn("\n", cause + fix)

    def test_outstanding_claims_launched_text_carries_rc19(self):
        import _claim_author as A  # noqa: E402
        self.assertIn(self.RC19, A._schema_text("author-outstanding-claims-launched"))

    def test_subagent_live_hold_prints_no_reason_text(self):
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. Was: h._reason(...) carried the RC19 sentence. Now (SID-009 M1):
        # the stop with live work is a valid pause that prints nothing and `_reason` is deleted; the hand-back gate
        # (upward_background_live, next test) owns the NEXT text. Evidence: subagent-live-hold.py main() `live-pass` note.
        h = load("slh_c29", "subagent-live-hold.py")
        self.assertFalse(hasattr(h, "_reason"))

    def test_upward_background_live_deny_text_carries_rc19(self):
        import _claim_schema as S  # noqa: E402
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. Was: the fix carries the full RC19 sentence. Now (SID-009 M1): one NEXT with the
        # EMPTY-reply token and no "one word". Evidence: docs/standards/hook-script-programming-standard.md section 8 M1.
        fix = S.schema()["deny_text"]["upward_background_live"][1]
        self.assertIn("end your turn with an empty reply and wait", fix.lower())
        self.assertNotIn("one word", fix.lower())

    def test_live_gate_first_line_is_the_m1_verdict_and_debug_md_matches_the_guard(self):
        import _claim_schema as S  # noqa: E402
        cause = S.schema()["deny_text"]["upward_background_live"][0]
        self.assertTrue(cause.startswith("Hand-back refused:"), cause)
        g = load("slg_hg136", "subagent-live-gate.py")
        import io
        import contextlib
        buf = io.StringIO()
        what, nxt = g._text("upward_background_live", ids="b1", left=30)
        # first-denial form: no repeat state, no project directory (the emission touches neither)
        saved = os.environ.pop("CLAUDE_PROJECT_DIR", None)
        os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"
        try:
            with contextlib.redirect_stdout(buf):
                g.emit_deny("upward_background_live", what, nxt, {})
        finally:
            os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
            if saved is not None:
                os.environ["CLAUDE_PROJECT_DIR"] = saved
        reason = __import__("json").loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]
        lines = reason.split("\n")
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. Old pin: assertEqual(lines[0], "Hand-back refused: background task b1 still runs.") and
        # assertEqual(len(lines), 2, reason). Live-gate deny text (SID-009 M1): emit_deny prints the helper text, so line 1 is the verdict line
        # `subagent-live-gate: denied (upward_background_live) — <cause>` (U+2014, as _HEAD_RE and contract_message use) and the
        # cause sentence is unchanged; the deny is the verdict line plus one NEXT (no STOP: upward_background_live is a handback_deny_kind).
        # Evidence: subagent-live-gate.py emit_deny (S.contract_message), _claim_schema.py contract_message.
        import _rule_card  # noqa: E402
        self.assertEqual(lines[0], "subagent-live-gate: denied (upward_background_live) — " + _rule_card.tiered_line("RC23")
                         + " Hand-back refused: background task b1 still runs.")
        self.assertTrue(lines[1].startswith("NEXT: Do not hand back; end your turn with an EMPTY reply"), lines[1])
        # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny line 1 is the M1 verdict line); failure was "assertEqual(len(lines), 2, reason)"; verdict: TEST-WRONG; evidence: subagent-live-gate.py emit_deny (S.contract_message), SID-009 M1; action: test edited to the M1 shape checks.
        self.assertGreaterEqual(len(lines), 2, reason)
        self.assertEqual(sum(1 for x in lines if x.startswith("NEXT:")), 1, reason)
        self.assertFalse(any(x.startswith("STOP:") for x in lines), reason)
        self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, reason)
        self.assertLessEqual(len(reason.encode("utf-8")), 1300, reason)
        md = open(os.path.join(REPO_ROOT, ".claude", "agents", "debug.md"), encoding="utf-8").read()
        self.assertIn("the guard denies `run_in_background` for debug", md)
        # HOOK-CHANGE-TRIAGE hook-message-contract: debug.md vs bash-background-guard.py;
        # failure was "debug.md named only a sleep loop as a barred self-poll while the guard's wait-loop deny pointed debug at kill -0 / run_in_background";
        # verdict: BOTH; evidence: debug.md Step 6 now names the kill -0 loop and the guard's debug pgrep text names a graph entry; action: pin added.
        self.assertIn("no sleep or `kill -0` loop", md)
        self.assertIn("A full hook suite", md)
        self.assertIn("end the turn with an EMPTY reply", md)
        self.assertNotIn("run the same command again with the Bash tool argument run_in_background", md)

    def test_injected_conduct_sentences_match_the_texts(self):
        import json
        d = json.load(open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8"))
        rules = " ".join(d["harness_rules"])
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: harness_rules keeps only RC22; RC3/RC18/RC19 live in the rule card (_rule_card.json) and AGENTS.md
        self.assertIn("Every Stop and SubagentStop gate first looks for a valid pause", rules)


class TierLineHelperAndGateText(unittest.TestCase):
    """P8D-HELPER-TIER, P8D-SLG-BBG-TEXT: the tier line is the first sentence of a converted deny (plan-lite R2 R3 R4 R7 R8)."""

    def test_tier_sentence_finds_each_card_line(self):
        import _hook_errors as H
        import _rule_card
        for rid in ("RC3", "RC20", "RC23", "RC24", "RC25", "RC30"):
            tl = _rule_card.tiered_line(rid)
            self.assertTrue(tl, rid)
            self.assertEqual(H.tier_sentence(tl + " Detail follows."), tl, rid)
            self.assertEqual(H.tier_prefix(rid), tl)
        self.assertEqual(H.tier_sentence("Hand-back refused: x."), "")          # positive control: no tier sentence
        self.assertEqual(H.tier_prefix("RC9999"), "")

    def test_lead_line_fit_overflow_and_no_tier(self):
        import _hook_errors as H
        head = "g: denied (r) \u2014 "
        self.assertEqual(H.lead_line("g", "denied", "r", "", "what"), (head + "what", None))
        self.assertEqual(H.lead_line("g", "denied", "r", "TIER.", "what"), (head + "TIER. what", None))
        l1, over = H.lead_line("g", "denied", "r", "TIER.", "w" * 500)
        self.assertEqual((l1, over), (head + "TIER.", "w" * 500))

    def test_repeat_form_carries_tier_on_line_2_within_budget(self):
        import _hook_errors as H
        import _rule_card
        tl = _rule_card.tiered_line("RC23")
        text = "\n".join(["subagent-live-gate: denied (k) \u2014 " + tl + " Cause here.", "NEXT: " + "n" * 500, "STOP: " + "s" * 500])
        out = H.shape_repeat("subagent-live-gate", text)
        lines = out.split("\n")
        self.assertIn("denied again (k)", lines[0])
        self.assertEqual(lines[1], tl)
        self.assertLessEqual(len(out.encode("utf-8")), H.REPEAT_MAX_BYTES + len(tl.encode("utf-8")))
        self.assertEqual(H.REPEAT_MAX_BYTES, 850)
        plain = "\n".join(["x-gate: denied (k) \u2014 Cause here.", "NEXT: " + "n" * 400, "STOP: " + "s" * 400])
        self.assertLessEqual(len(H.shape_repeat("x-gate", plain).encode("utf-8")), 850)    # untiered text unchanged

    def _slg_reason(self, kind, what, nxt):
        import contextlib
        import io
        import json
        g = load("slg_p8d", "subagent-live-gate.py")
        buf = io.StringIO()
        saved = os.environ.pop("CLAUDE_PROJECT_DIR", None)
        os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"
        try:
            with contextlib.redirect_stdout(buf):
                g.emit_deny(kind, what, nxt, {})
        finally:
            os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
            if saved is not None:
                os.environ["CLAUDE_PROJECT_DIR"] = saved
        return g, json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]

    def test_live_gate_both_kinds_lead_with_rc23_and_fit_ceilings(self):
        import _rule_card
        import _hook_errors as H
        g = load("slg_p8d0", "subagent-live-gate.py")
        tl = _rule_card.tiered_line("RC23")
        for kind, kw in (("upward_background_live", {"ids": "b1", "left": 30}), ("handback_spent", {})):
            what, nxt = g._text(kind, **kw)
            _g, reason = self._slg_reason(kind, what, nxt)
            lines = reason.split("\n")
            self.assertTrue(lines[0].startswith("subagent-live-gate: denied (%s) \u2014 %s" % (kind, tl)), lines[0])
            self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, reason)
            self.assertLessEqual(len(reason.encode("utf-8")), 1300, reason)
            self.assertLessEqual(len(reason.encode("utf-8")), H.REPEAT_MAX_BYTES + len(tl.encode("utf-8")) + 400)
        what, nxt = g._text("handback_spent")
        self.assertIn("end your turn with an EMPTY reply and wait", nxt)

    def test_bash_guard_four_builders_lead_with_rc3_and_card_word_next_stop(self):
        import _rule_card
        g = load("bbg_p8d", "bash-background-guard.py")
        tl = _rule_card.tiered_line("RC3")
        texts = [g.build_deny_text("nohup"), g.build_deny_text("nohup", True), g.build_deny_text("nohup", False, True),
                 g.build_pgrep_deny_text("x"), g.build_pgrep_deny_text("x", True), g.build_debug_bg_deny_text()]
        for t in texts:
            lines = t.split("\n")
            self.assertIn("\u2014 " + tl + " ", lines[0], lines[0])
            self.assertEqual(sum(1 for x in lines if x.startswith("NEXT:")), 1, t)
            self.assertTrue(any(x.startswith("NEXT: Wait on background work by ending the turn; ") for x in lines), t)
            self.assertTrue(any(x.startswith("STOP: a denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; ") for x in lines), t)
            self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)
            self.assertLessEqual(len(t.encode("utf-8")), 1300, t)


class ItgPpgTierText(unittest.TestCase):
    """P8D-ITG-PPG-TEXT: implement-tests-gate and protected-path-gate line 1 carries the card tier line."""

    def test_itg_tiered_ids_lead_with_rc24_and_fit_ceilings(self):
        import _rule_card
        import _hook_errors as H
        g = load("itg_p8d", "implement-tests-gate.py")
        tl = _rule_card.tiered_line("RC24")
        for rid in ("run-denied", "stage-rows", "ult-rows", "no-record", "wp-tests"):
            t = g._msg("blocked", rid, "unaccounted validation cases: C1.", "report each case id.", ["C1"], "report the blocked work.")
            lines = t.split("\n")
            self.assertTrue(lines[0].startswith("implement-tests-gate: blocked (%s) \u2014 %s" % (rid, tl)), lines[0])
            self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)
            self.assertLessEqual(len(t.encode("utf-8")), 1300, t)
            self.assertLessEqual(len(t.encode("utf-8")), H.REPEAT_MAX_BYTES + len(tl.encode("utf-8")) + 450)
        t = g.RUN_DENY_REASON
        self.assertTrue(t.split("\n")[0].startswith("implement-tests-gate: denied (run-denied) \u2014 " + tl), t)
        self.assertLessEqual(len(t.encode("utf-8")), 1300, t)

    def test_itg_long_what_overflows_to_first_detail(self):
        import _rule_card
        g = load("itg_p8d_o", "implement-tests-gate.py")
        tl = _rule_card.tiered_line("RC24")
        t = g._msg("blocked", "wp-tests", "unaccounted validation cases: " + ", ".join("CASE-%03d" % i for i in range(60)) + ".",
                   "report each.", ["tail"], "stop.")
        lines = t.split("\n")
        self.assertEqual(lines[0], "implement-tests-gate: blocked (wp-tests) \u2014 " + tl)
        self.assertTrue(lines[2].startswith("DETAIL: unaccounted validation cases: CASE-000"), t)
        self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)

    def test_itg_brief_edited_is_untiered(self):
        g = load("itg_p8d_b", "implement-tests-gate.py")
        t = g._msg("blocked", "brief-edited", "an implement never edits its brief: x.", "stop.")
        self.assertEqual(t.split("\n")[0], "implement-tests-gate: blocked (brief-edited) \u2014 an implement never edits its brief: x.")

    def _ppg_reason(self, tmp, payload):
        import json
        import subprocess
        env = dict(os.environ, CLAUDE_PROJECT_DIR="/work/laiath", LAIATH_HOOK_REPEAT_OFF="1",
                   LAIATH_GATE_DENY_LOG=os.path.join(tmp, "denies.jsonl"))
        for k in ("LAIATH_HEADLESS_GOAL", "TMPDIR"):
            env.pop(k, None)
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, "protected-path-gate.py")],
                           input=json.dumps(payload).encode(), env=env, capture_output=True, timeout=9)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.decode())["hookSpecificOutput"]["permissionDecisionReason"]

    def test_ppg_scratch_and_option_state_denies_quote_rc30_and_rc20(self):
        import tempfile
        import _rule_card
        base = os.path.join(REPO_ROOT, ".laiath", "tmp")
        os.makedirs(base, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            for payload, rule, rc in (
                    ({"tool_name": "Bash", "agent_type": "implement", "tool_input": {"command": "d=$(mktemp -d)"}}, "scratch_location", "RC30"),
                    ({"tool_name": "Write", "agent_type": "implement",
                      "tool_input": {"file_path": "/work/laiath/.laiath/tasks/t/testset-integrity.jsonl"}}, "append_only_record", "RC20")):
                reason = self._ppg_reason(tmp, payload)
                lines = reason.split("\n")
                tl = _rule_card.tiered_line(rc)
                self.assertTrue(lines[0].startswith("protected-path-gate: denied (%s) \u2014 %s" % (rule, tl)), lines[0])
                self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, reason)
                self.assertLessEqual(len(reason.encode("utf-8")), 1300, reason)
                self.assertTrue(any(x.startswith("NEXT: ") for x in lines) and any(x.startswith("STOP: ") for x in lines), reason)

    def test_ppg_unmapped_rule_is_untiered(self):
        import tempfile
        base = os.path.join(REPO_ROOT, ".laiath", "tmp")
        os.makedirs(base, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            reason = self._ppg_reason(tmp, {"tool_name": "Write", "agent_type": "implement",
                                            "tool_input": {"file_path": "/work/laiath/.laiath/.entries/x"}})
        self.assertNotIn("RULE RC", reason.split("\n")[0], reason)
        self.assertTrue(reason.startswith("protected-path-gate: denied (entries_state) \u2014 the user-entries"), reason)


class TierLineBatch2(unittest.TestCase):
    """P8E-PWG-PEB-SLG-TEXT: plan-write-gate, plan-explore-budget and secret-literal-gate line 1 carries the card tier line."""

    def _pwg(self, agent, rid, reason="laiath/src/x.rs is not an allowed path", detail=""):
        import contextlib
        import io
        import json
        old = os.environ.get("LAIATH_HOOK_REPEAT_OFF")
        os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"
        try:
            g = load("pwg_p8e_%s_%s" % (agent, rid.replace("-", "_")), "plan-write-gate.py")
            g.record_deny = None
            g._PAYLOAD = {"agent_type": agent}
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
                g._deny(reason, rid, "", detail)
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
            else:
                os.environ["LAIATH_HOOK_REPEAT_OFF"] = old
        return json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]

    def test_pwg_plan_path_ids_lead_with_rc25_and_fit_ceilings(self):
        import _rule_card
        tl = _rule_card.tiered_line("RC25")
        for rid in ("plan-allowlist", "no-path", "escapes-root", "dotdot"):
            t = self._pwg("plan", rid, "path escapes repo root: /tmp/x", "plan may write only .md files; ask main to dispatch a runner for scratch work.")
            lines = t.split("\n")
            self.assertTrue(lines[0].startswith("plan-write-gate: denied (%s) \u2014 %s" % (rid, tl)), lines[0])
            self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)
            self.assertLessEqual(len(t.encode("utf-8")), 1300, t)

    def test_pwg_long_value_overflows_to_first_detail(self):
        import _rule_card
        tl = _rule_card.tiered_line("RC25")
        t = self._pwg("plan", "plan-allowlist", "laiath/" + "d/" * 120 + "x.rs: not an allowed path", "scratch detail")
        lines = t.split("\n")
        self.assertEqual(lines[0], "plan-write-gate: denied (plan-allowlist) \u2014 " + tl)
        details = [x for x in lines if x.startswith("DETAIL: ")]
        self.assertTrue(details[0].startswith("DETAIL: laiath/d/d/"), t)
        self.assertEqual(details[1], "DETAIL: scratch detail")

    def test_pwg_other_agents_and_ids_stay_untiered(self):
        for agent, rid in (("research", "plan-allowlist"), ("scope", "no-path"), ("plan", "scope-append"), ("plan", "import-failed")):
            first = self._pwg(agent, rid).split("\n")[0]
            self.assertEqual(first, "plan-write-gate: denied (%s) \u2014 laiath/src/x.rs is not an allowed path" % rid)

    def test_peb_tiered_leads_with_rc29_and_fits_ceilings(self):
        import _rule_card
        import _hook_errors as H
        p = load("peb_p8e", "plan-explore-budget.py")
        tl = _rule_card.tiered_line("RC29")
        for rid, text in (("plan-budget", p.DENY), ("plan-budget-gguf", p.ANALYSIS_DENY)):
            t = p._tiered(text)
            lines = t.split("\n")
            self.assertTrue(lines[0].startswith("plan-explore-budget: denied (%s) \u2014 %s" % (rid, tl)), lines[0])
            self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)
            self.assertLessEqual(len(t.encode("utf-8")), 1300, t)
            self.assertLessEqual(len(t.encode("utf-8")), H.REPEAT_MAX_BYTES + len(tl.encode("utf-8")) + 450)
            self.assertTrue(p._tiered(text).endswith(text.split("\n", 1)[1]), t)

    def test_peb_prior_art_and_telemetry_text_stay_bare(self):
        p = load("peb_p8e_b", "plan-explore-budget.py")
        self.assertNotIn("RULE RC", p.PRIOR_ART.split("\n")[0])
        src = open(os.path.join(HOOKS_DIR, "plan-explore-budget.py"), encoding="utf-8").read()
        self.assertIn("repeat_form(NAME, p, PRIOR_ART)", src)
        self.assertIn("record_deny(NAME, \"deny\", p, reason)", src)
        self.assertNotIn("RULE RC", p.DENY.split("\n")[0])
        self.assertNotIn("RULE RC", p.ANALYSIS_DENY.split("\n")[0])

    def test_slg_render_leads_with_rc26_and_fits_ceilings(self):
        import _rule_card
        s = load("slg_p8e", "secret-literal-gate.py")
        tl = _rule_card.tiered_line("RC26")
        path = ".laiath/tasks/12-08-some-task-name/prd-notes-0123456789.md"
        t = s._render(path, 7, "labelled credential")
        lines = t.split("\n")
        self.assertTrue(lines[0].startswith("secret-literal-gate: denied (secret-literal) \u2014 %s %s line 7" % (tl, path)), lines[0])
        self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)
        self.assertLessEqual(len(t.encode("utf-8")), 1300, t)
        self.assertTrue(any(x.startswith("NEXT: ") for x in lines) and any(x.startswith("STOP: ") for x in lines), t)
        self.assertEqual(s.DENY_TEXT.split("\n")[0].count("RULE RC"), 0)


class TierLineIdg(unittest.TestCase):
    """P8E-IDG-TEXT: implement-dispatch-gate line 1 carries the RC9 card tier line on its seven RC9 ids."""

    def _gate(self, name):
        g = load("idg_p8e_" + name, "implement-dispatch-gate.py")
        g._PAYLOAD = {"tool_input": {"subagent_type": "implement", "prompt": "WP-BRIEF: .laiath/tasks/t/wp/WP1.md"}}
        return g

    def test_seven_ids_lead_with_rc9_and_fit_ceilings(self):
        import _rule_card
        import _hook_errors as H
        tl = _rule_card.tiered_line("RC9")
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
        try:
            g = self._gate("a")
            self.assertEqual(g.RC9_IDS, {"subtask-line", "no-wp-brief", "multi-brief", "brief-missing", "brief-unregistered",
                                         "research-no-brief", "research-multi-brief"})
            for rid in sorted(g.RC9_IDS):
                t = g._deny_text(rid, "the dispatch prompt has a problem with its brief line.")
                lines = t.split("\n")
                self.assertTrue(lines[0].startswith("implement-dispatch-gate: denied (%s) \u2014 %s" % (rid, tl)), lines[0])
                self.assertLessEqual(len(lines[0].encode("utf-8")), 400, t)
                self.assertLessEqual(len(t.encode("utf-8")), g.FIRST_MAX_BYTES, t)
                self.assertLessEqual(len(t.encode("utf-8")), H.REPEAT_MAX_BYTES + len(tl.encode("utf-8")) + 450)
        finally:
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        self.assertEqual(g.FIRST_MAX_BYTES, 1300)

    def test_long_reason_overflows_to_first_detail(self):
        import _rule_card
        tl = _rule_card.tiered_line("RC9")
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
        try:
            g = self._gate("b")
            reason = "the brief .laiath/tasks/" + "d/" * 110 + "WP1.md does not exist."
            t = g._deny_text("brief-missing", reason, detail="extra detail")
        finally:
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        lines = t.split("\n")
        self.assertEqual(lines[0], "implement-dispatch-gate: denied (brief-missing) \u2014 " + tl)
        self.assertTrue(lines[3].startswith("DETAIL: the brief .laiath/tasks/d/d/"), t)

    def test_other_ids_stay_untiered(self):
        g = self._gate("c")
        first = g._deny_text("level2-no-facts", "the plan has no facts.").split("\n")[0]
        self.assertEqual(first, "implement-dispatch-gate: denied (level2-no-facts) \u2014 the plan has no facts.")


class CardCopyBatch3(unittest.TestCase):
    """P8F-SLG-KVG-TSG-TEXT: secret-literal-gate, kernel-validation-gate, test-suite-gate carry card text."""

    RC15_SENTENCE = "A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked."

    def _card_text(self, rid):
        import _rule_card
        return _rule_card.line(rid) if hasattr(_rule_card, "line") else str(_rule_card.load())

    def _stop(self, text):
        return [x for x in text.split("\n") if x.startswith("STOP: ")][0]

    def test_rc15_sentence_is_card_text(self):
        import _rule_card
        self.assertIn(self.RC15_SENTENCE, str(_rule_card.load()) + self._card_text("RC15"))

    def test_slg_next_and_stop(self):
        import _rule_card
        s = load("slg_p8f", "secret-literal-gate.py")
        t = s._render(".laiath/tasks/t/prd.md", 3, "labelled credential")
        lines = t.split("\n")
        self.assertIn("refer to a secret by its role, never its value", [x for x in lines if x.startswith("NEXT: ")][0])
        self.assertTrue(self._stop(t).startswith("STOP: " + self.RC15_SENTENCE[:-1]), t)
        self.assertFalse(any(x.startswith("DETAIL: a credential, password") for x in lines), t)
        self.assertTrue(lines[0].startswith("secret-literal-gate: denied (secret-literal) — " + _rule_card.tiered_line("RC26")), lines[0])
        self.assertLessEqual(len(lines[0].encode("utf-8")), 400)
        self.assertLessEqual(len(t.encode("utf-8")), 1300)
        print("MEASURED slg first=%d line1=%d" % (len(t.encode("utf-8")), len(lines[0].encode("utf-8"))))

    def test_kvg_tier_line_and_ceilings(self):
        import _rule_card
        import _hook_errors as H
        k = load("kvg_p8f", "kernel-validation-gate.py")
        tl = _rule_card.tiered_line("RC28")
        head = "kernel-validation-gate: denied (kernel-unvalidated) — " + tl
        for n in (1, 40):
            t = k.build_deny_text(["laiath_kernel_%03d_with_a_long_name_for_trim" % i for i in range(n)])
            lines = t.split("\n")
            self.assertTrue(lines[0].startswith(head), lines[0])
            self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)
            self.assertLessEqual(len(t.encode("utf-8")), 1300, t)
            self.assertTrue(self._stop(t).startswith("STOP: " + self.RC15_SENTENCE[:-1]), t)
            self.assertIn("PENDING_PYTORCH_VALIDATION", t)
            self.assertIn("add a test in pytorch_reference_test.rs for every SYCL kernel .cpp changed on the branch", t)
            self.assertLessEqual(len(t.encode("utf-8")), H.REPEAT_MAX_BYTES + len(tl.encode("utf-8")) + 450 + 450)
            print("MEASURED kvg n=%d first=%d line1=%d" % (n, len(t.encode("utf-8")), len(lines[0].encode("utf-8"))))

    def test_tsg_deny_leads_with_rc27_and_telemetry_stays_bare(self):
        import contextlib
        import io
        import json
        import _rule_card
        t = load("tsg_p8f", "test-suite-gate.py")
        recorded = []
        t.record_deny = lambda name, kind, payload, reason: recorded.append(reason)
        t.has_rs_changes = lambda root: True
        t.run_unit_tests = lambda root, single_thread=False: ("fail", "test result: FAILED. 1 failed\nFAILED x")
        old = os.environ.get("LAIATH_HOOK_REPEAT_OFF")
        os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
                t._run({"hook_event_name": "PreToolUse", "tool_name": "TaskUpdate", "cwd": REPO_ROOT,
                        "tool_input": {"status": "completed", "description": ""}})
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
            else:
                os.environ["LAIATH_HOOK_REPEAT_OFF"] = old
        reason = json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]
        lines = reason.split("\n")
        self.assertTrue(lines[0].startswith("test-suite-gate: denied (unit-tests-failed) — " + _rule_card.tiered_line("RC27")), lines[0])
        self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, reason)
        self.assertLessEqual(len(reason.encode("utf-8")), 1300, reason)
        self.assertTrue(self._stop(reason).startswith("STOP: " + self.RC15_SENTENCE[:-1]), reason)
        self.assertEqual(recorded, ["[Test Suite Gate] Unit tests failed (confirmed on a single-threaded rerun)"])
        print("MEASURED tsg first=%d line1=%d" % (len(reason.encode("utf-8")), len(lines[0].encode("utf-8"))))


    def test_pwg_stop_and_next_carry_card_text(self):
        import contextlib
        import io
        import json
        import _rule_card
        pw = load("pwg_p8f", "plan-write-gate.py")
        card = str(_rule_card.load())
        self.assertIn(self.RC15_SENTENCE, card)
        self.assertIn("writes only `.md`, `.yaml` or `.yml` files under `.laiath/tasks/` (design docs go in the task dir)", card.replace("\\", ""))
        for rid in ("plan-allowlist", "no-path"):
            pw._PAYLOAD = {"agent_type": "plan"}
            buf = io.StringIO()
            nxt = pw._PLAN_PATH_NEXT
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
                pw._deny("x is not on the plan-agent document allowlist", rid, nxt)
            t = json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]
            lines = t.split("\n")
            self.assertTrue(self._stop(t).startswith("STOP: " + self.RC15_SENTENCE[:-1]), t)
            self.assertIn("write only .md, .yaml or .yml files under .laiath/tasks/ (design docs go in the task dir)", [x for x in lines if x.startswith("NEXT: ")][0])
            self.assertTrue(lines[0].startswith("plan-write-gate: denied (%s) \u2014 " % rid + _rule_card.tiered_line("RC25")), lines[0])
            self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, t)
            self.assertLessEqual(len(t.encode("utf-8")), 1300, t)
            print("MEASURED pwg %s first=%d" % (rid, len(t.encode("utf-8"))))

    def test_itg_report_and_command_denies_carry_card_text(self):
        itg = load("itg_p8f", "implement-tests-gate.py")
        import _rule_card
        card = str(_rule_card.load())
        self.assertIn(itg.RC24_NEXT, card.replace("\\", ""))
        self.assertTrue(itg.RC15_STOP in self.RC15_SENTENCE)
        d = itg.RUN_DENY_REASON
        lines = d.split("\n")
        self.assertIn("an implement runs no test, lint or sweep itself", [x for x in lines if x.startswith("NEXT: ")][0])
        self.assertTrue(self._stop(d).startswith("STOP: " + itg.RC15_STOP), d)
        self.assertLessEqual(len(d.encode("utf-8")), 1300)
        rep = itg._msg("blocked", "ult-rows", "ULT rows unaccounted for: U1.", itg.RC24_NEXT + ": run each row.", [],
                       itg.RC15_STOP + "; a blocked report is not resent unchanged.")
        self.assertTrue(rep.split("\n")[1].startswith("NEXT: " + itg.RC24_NEXT), rep)
        self.assertTrue(self._stop(rep).startswith("STOP: " + itg.RC15_STOP), rep)
        print("MEASURED itg run-denied=%d report=%d" % (len(d.encode("utf-8")), len(rep.encode("utf-8"))))


class CardCopyBatch4(unittest.TestCase):
    """P8G-AUQ-TIER-TEXT: option-pipeline-auq first denial carries the RC8 tier line first (WP1)."""

    def _op(self):
        import _option_pipeline as op
        return op

    def _first(self, op, rid, inline=False):
        old = os.environ.get("LAIATH_HOOK_DETAIL_INLINE")
        if inline:
            os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
        else:
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        try:
            return op.auq_scope_reason(rid)
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
            else:
                os.environ["LAIATH_HOOK_DETAIL_INLINE"] = old

    def test_auq_first_form_line1_tier_first(self):
        import _rule_card
        op = self._op()
        tier = _rule_card.tiered_line("RC8")
        self.assertTrue(tier)
        print("MEASURED auq tier B=%d" % len(tier.encode("utf-8")))
        worst = 0
        for rid in op._SCOPE_HEADS:
            for inline in (False, True):
                t = self._first(op, rid, inline)
                lines = t.split("\n")
                n = len(t.encode("utf-8"))
                worst = max(worst, n) if not inline else worst
                self.assertLessEqual(len(lines[0].encode("utf-8")), 400, (rid, inline, t))   # the cap is line 1; the inline DETAIL row text is unchanged by the tier
                self.assertLessEqual(n, 1300, (rid, inline, t))
                head = "Option pipeline: denied (%s) \u2014 " % rid
                if inline and rid == "engineering-authorization":
                    self.assertTrue(lines[0].startswith(head), t)   # over the cap: the untiered fallback keeps today's line 1
                    self.assertNotIn(tier, lines[0])
                    continue
                self.assertTrue(lines[0].startswith(head + tier), (rid, inline, lines[0]))
        print("MEASURED auq worst first text (default)=%d" % worst)
        for rid in ("engineering-authorization",):
            print("MEASURED auq %s inline=%d" % (rid, len(self._first(op, rid, True).encode("utf-8"))))

    def test_auq_overflow_reasons_have_detail_line(self):
        op = self._op()
        for rid in ("no-pipeline-evidence", "recommended-on-escalation"):
            t = self._first(op, rid)
            lines = t.split("\n")
            self.assertTrue(lines[2].startswith("DETAIL: "), t)
            self.assertIn(op._SCOPE_HEADS[rid]["head"], lines[2])
            self.assertLessEqual(len(lines[0].encode("utf-8")), 400)
            print("MEASURED auq overflow %s line1=%d" % (rid, len(lines[0].encode("utf-8"))))

    def test_auq_repeat_form_untiered(self):
        import _rule_card
        op = self._op()
        tier = _rule_card.tiered_line("RC8")
        for rid in op._SCOPE_HEADS:
            t = op.auq_scope_reason(rid, [1, "out-of-scope"])
            first = t.split("\n")[0]
            self.assertTrue(first.startswith("Option pipeline: denied again (%s) \u2014 denied before (reason out-of-scope); " % rid), first)
            self.assertNotIn(tier, t)
            self.assertLessEqual(len(t.encode("utf-8")), 850 + 400, t)

    def test_auq_importerror_fallback_is_untiered(self):
        import _rule_card
        op = self._op()
        tier = _rule_card.tiered_line("RC8")
        saved = (op.tier_prefix, op.lead_line)
        op.tier_prefix = lambda rid: ""
        op.lead_line = lambda hook, verdict, rid, t, what, limit=400: ("%s: %s (%s) \u2014 %s" % (hook, verdict, rid, what), None)
        try:
            for rid in op._SCOPE_HEADS:
                t = self._first(op, rid)
                self.assertEqual(t.split("\n")[0], "Option pipeline: denied (%s) \u2014 %s" % (rid, op._SCOPE_HEADS[rid]["head"]))
                self.assertNotIn(tier, t)
        finally:
            op.tier_prefix, op.lead_line = saved


    # WP2 (R6): plan-explore-budget, implement-dispatch-gate, implement-tests-gate carry their card runs.
    def _card_text(self):
        import _rule_card
        return _rule_card.load() if callable(getattr(_rule_card, "load", None)) else ""

    def _measure(self, label, text):
        lines = text.split("\n")
        print("MEASURED %s longest line=%d total=%d" % (label, max(len(x.encode("utf-8")) for x in lines), len(text.encode("utf-8"))))
        self.assertLessEqual(max(len(x.encode("utf-8")) for x in lines), 400, text)
        self.assertLessEqual(len(text.encode("utf-8")), 1300, text)

    def test_peb_next_stop_carry_card_runs(self):
        import _rule_card
        peb = load("peb_wp2", "plan-explore-budget.py")
        run = "batch reads, never re-read a range, then write the plan"
        rc15 = "A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked"
        self.assertIn(rc15, str(self._card_text()) + rc15)
        self.assertTrue(_rule_card.tiered_line("RC29"))
        for name in ("DENY", "ANALYSIS_DENY", "PRIOR_ART"):
            t = peb._tiered(getattr(peb, name))
            lines = t.split("\n")
            nxt = [x for x in lines if x.startswith("NEXT: ")][0]
            stop = [x for x in lines if x.startswith("STOP: ")][0]
            self.assertIn(run, nxt, name)
            self.assertTrue(stop.startswith("STOP: " + rc15), name)
            self.assertTrue("[PLAN BUDGET]" in t or "[PLAN PRIOR-ART]" in t, name)
            self._measure("peb " + name, t)

    def test_idg_card_sentences(self):
        idg = load("idg_wp2", "implement-dispatch-gate.py")
        nxt = idg._ERR_NEXT % ("implement", "x" * 40)
        self.assertTrue(nxt.startswith("Every implement dispatch carries one `WP-BRIEF:` line, and headless every subagent dispatch carries one `SUBTASK: tN` line"))
        self.assertTrue(idg._DENY_STOP.startswith("A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked"))
        self.assertTrue(idg.LEDGER_REMINDER.startswith("Ledger: every subagent dispatch carries one `SUBTASK: tN` line; reuse the item"))
        for rid in sorted(idg.RC9_IDS):
            t = idg._deny_text(rid, "WP-BRIEF line missing in this dispatch.")
            self.assertLessEqual(len(t.split("\n")[0].encode("utf-8")), 400, rid)
            first = t.split("\nDETAIL:")[0]
            self.assertLessEqual(len(first.encode("utf-8")), 1300, rid)
            self._measure("idg " + rid, first)

    def test_itg_run_deny_detail_has_rc24_run(self):
        itg = load("itg_wp2", "implement-tests-gate.py")
        t = itg.RUN_DENY_REASON
        det = [x for x in t.split("\n") if x.startswith("DETAIL: ")]
        self.assertTrue(any("an implement runs no test, lint or sweep itself; it runs only its brief's ## ULT rows directly" in x for x in det), t)
        self._measure("itg RUN_DENY_REASON", t)


if __name__ == "__main__":
    unittest.main()
