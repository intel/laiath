# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""phase-audit-enforcer: transcript-computed audit, narrowed trigger, pending file, two blocks."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HOOKS = Path(__file__).resolve().parent.parent
REPO = HOOKS.parent.parent
HOOK = HOOKS / "phase-audit-enforcer.py"
TMP_BASE = REPO / ".laiath" / "tmp" / "run"
SID = "sess-1"

_spec = importlib.util.spec_from_file_location("phase_audit_enforcer", HOOK)
M = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(HOOKS))
_spec.loader.exec_module(M)

TRANSITION = "python .laiath/scripts/subtasks.py set t3 completed --evidence x"
INDEX = ("| S-504 | brainstorm-interview-flow | x.yaml |\n"
         "| S-519 | task-force-session | y.yaml |\n")


def user(text):
    return {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}


def asst(text):
    return {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def tool(name, **inp):
    return {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "x", "name": name, "input": inp}]}}


def write_lines(path, entries, mode="w"):
    with open(path, mode, encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


class Base(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self._td = tempfile.TemporaryDirectory(dir=str(TMP_BASE))
        self.root = Path(self._td.name)
        self.tp = self.root / "t.jsonl"
        self._env = {k: os.environ.pop(k) for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID",
                                                     "LAIATH_TMP_ROOT") if k in os.environ}

    def tearDown(self):
        os.environ.update(self._env)
        self._td.cleanup()

    def run_hook(self, payload, env_extra=None):
        env = os.environ.copy()
        for k in ("LAIATH_HEADLESS_GOAL", "SKIP_PHASE_AUDIT", "CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID",
                  "LAIATH_SESSION_ID", "LAIATH_TMP_ROOT"):
            env.pop(k, None)
        env["CLAUDE_PROJECT_DIR"] = str(self.root)
        env.update(env_extra or {})
        p = {"session_id": SID, "cwd": str(self.root)}
        p.update(payload)
        return subprocess.run([sys.executable, str(HOOK)], input=json.dumps(p), capture_output=True,
                              text=True, env=env, encoding="utf-8", timeout=60)

    def stop(self, entries=None, **extra):
        if entries is not None:
            write_lines(self.tp, entries)
        payload = {"hook_event_name": "Stop", "transcript_path": str(self.tp), "stop_hook_active": False}
        payload.update(extra)
        return self.run_hook(payload)

    def state(self):
        p = M.state_path(self.root, SID)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


class Trigger(Base):
    def test_pa_trigger_prose_passed_no_block_no_pending(self):
        r = self.stop([user("go"), tool("Bash", command=TRANSITION), asst("I think phase 2 passed without issue.")])
        self.assertEqual((r.returncode, r.stdout.strip()), (0, ""))
        self.assertIsNone(self.state())

    def test_pa_trigger_heading_with_tool_use_writes_pending(self):
        r = self.stop([user("go"), tool("Bash", command=TRANSITION), asst("## Phase 2 complete\nall good")])
        self.assertEqual((r.returncode, r.stdout.strip()), (0, ""))
        st = self.state()
        self.assertIn("PHASE-AUDIT", st["pending"])
        self.assertEqual(st["offset"], self.tp.stat().st_size)

    def test_pa_trigger_heading_without_tool_use_nothing(self):
        r = self.stop([user("go"), asst("## Phase 2 complete\nall good")])
        self.assertEqual(r.stdout.strip(), "")
        self.assertIsNone(self.state())

    def test_pa_trigger_tool_use_before_last_user_turn_not_counted(self):
        r = self.stop([tool("Bash", command=TRANSITION), user("next"), asst("## Phase 2 complete")])
        self.assertIsNone(self.state())
        self.assertEqual(r.stdout.strip(), "")

    def test_pa_trigger_zh_heading_with_corroboration(self):
        self.stop([user("go"), tool("Agent", subagent_type="check", prompt="x"), asst("阶段完成\n细节")])
        self.assertIsNotNone(self.state())

    def test_pa_trigger_headless_window_without_user_entries(self):
        # headless window = no user text entry: the whole window is the current turn
        self.assertEqual(M.turn_start([tool("Bash", command=TRANSITION), asst("x")]), 0)
        self.stop([tool("Bash", command=TRANSITION), asst("**Phase 3 complete**")])
        self.assertIsNotNone(self.state())

    def test_pa_trigger_claim_patterns_unit(self):
        self.assertTrue(M.claim_hits("## Phase 2 complete"))
        self.assertTrue(M.claim_hits("- Task force done"))
        self.assertFalse(M.claim_hits("see that phase 2 passed"))
        self.assertFalse(M.claim_hits("the work of phase 2 complete?"))


class Compute(Base):
    def test_pa_compute_skills_and_knowledge(self):
        entries = [user("brainstorm interview flow please"),
                   tool("Skill", skill="laiath:debug"), tool("Skill", skill="laiath:debug"),
                   tool("Read", file_path=str(self.root / "docs/architecture/a.md")),
                   tool("Read", file_path="/elsewhere/x.txt"),
                   tool("Read", file_path=str(self.root / "skills/foo/SKILL.md"))]
        a = M.compute_audit(entries, INDEX, self.root)
        self.assertEqual(a["skills"], ["laiath:debug"])
        self.assertEqual(a["knowledge"], ["docs/architecture/a.md", "skills/foo/SKILL.md"])
        self.assertEqual(a["skill_reads"], ["skills/foo/SKILL.md"])
        self.assertEqual(a["tool_calls"], 5)

    def test_pa_compute_keyword_candidate_from_index_row(self):
        entries = [user("start the brainstorm interview flow"), tool("Bash", command="ls")]
        a = M.compute_audit(entries, INDEX, self.root)
        self.assertEqual(a["missed"], ["S-504 brainstorm-interview-flow"])
        used = M.compute_audit(entries + [tool("Skill", skill="brainstorm-interview-flow")], INDEX, self.root)
        self.assertEqual(used["missed"], [])
        self.assertEqual(M.compute_audit(entries, "", self.root)["missed"], [])

    def test_pa_compute_truncated_window_flag(self):
        write_lines(self.tp, [user("u%d" % i) for i in range(50)])
        entries, size, trunc = M.read_window(str(self.tp), 0, cap=200)
        self.assertTrue(trunc)
        self.assertTrue(0 < len(entries) < 50)
        _, _, full = M.read_window(str(self.tp), 0)
        self.assertFalse(full)


class Block(Base):
    def test_pa_block_unavailable_transcript_missing(self):
        r = self.run_hook({"hook_event_name": "Stop", "transcript_path": str(self.root / "nope.jsonl"),
                           "stop_hook_active": False, "last_assistant_message": "## Phase 2 complete"})
        self.assertIn('"decision": "block"', r.stdout)
        self.assertIn("(phase-audit-unavailable)", r.stdout)

    def test_pa_block_contradicts_unused_skill(self):
        msg = "## Phase 2 — Skill/Knowledge Audit\n- Skills invoked: [S-1: ghost-skill]\n- Knowledge cited: [docs/none.md: x]\n"
        r = self.stop([user("go"), tool("Skill", skill="real-skill"), asst(msg)])
        self.assertIn("(phase-audit-contradicts)", r.stdout)
        self.assertIn("ghost-skill", r.stdout)

    def test_pa_block_used_skill_passes(self):
        msg = "## Phase 2 — Skill/Knowledge Audit\n- Skills invoked: [S-1: real-skill]\n- Knowledge cited: [docs/a.md: x]\n"
        r = self.stop([user("go"), tool("Skill", skill="real-skill"), tool("Read", file_path=str(self.root / "docs/a.md")), asst(msg)])
        self.assertEqual(r.stdout.strip(), "")

    def test_pa_block_empty_and_understating_pass(self):
        empty = "## Phase 2 — Skill/Knowledge Audit\n- Skills invoked: []\n- Knowledge cited: none\n"
        r = self.stop([user("go"), tool("Skill", skill="real-skill"), asst(empty)])
        self.assertEqual(r.stdout.strip(), "")

    def test_pa_block_exits_for_guards(self):
        bad = [user("go"), asst("## Phase 2 complete")]
        write_lines(self.tp, bad)
        base = {"hook_event_name": "Stop", "transcript_path": str(self.tp), "last_assistant_message": "## Phase 2 complete"}
        miss = dict(base, transcript_path=str(self.root / "nope.jsonl"))
        self.assertIn("block", self.run_hook(miss).stdout)  # positive control: the block fires without a guard
        self.assertEqual(self.run_hook(dict(miss, stop_hook_active=True)).stdout.strip(), "")
        self.assertEqual(self.run_hook(miss, {"SKIP_PHASE_AUDIT": "1"}).stdout.strip(), "")
        self.assertEqual(self.run_hook(dict(miss, background_tasks=[{"status": "running"}])).stdout.strip(), "")
        task = self.root / ".laiath" / "tasks" / "r1"
        task.mkdir(parents=True)
        (task / "task.json").write_text(json.dumps({"meta": {"workflow": "research"}}), encoding="utf-8")
        (self.root / ".laiath" / ".current-task").write_text("r1\n", encoding="utf-8")
        # HOOK-CHANGE-TRIAGE 2026-12-21 task-isolation WP1-WP8: pointer is session-scoped when the payload has a session_id; fixture writes the session file too; verdict: TEST-WRONG
        (self.root / ".laiath" / ".sessions").mkdir(exist_ok=True)
        (self.root / ".laiath" / ".sessions" / f"{SID}.task").write_text("r1\n", encoding="utf-8")
        self.assertEqual(self.run_hook(miss).stdout.strip(), "")

    def test_pa_block_skip_text_in_turn_exits(self):
        r = self.stop([user("go"), tool("Bash", command=TRANSITION), asst("## Phase 2 complete\nSKIP_PHASE_AUDIT")])
        self.assertEqual(r.stdout.strip(), "")
        self.assertIsNone(self.state())


class Window(Base):
    def test_pa_window_second_audit_starts_at_saved_offset(self):
        self.stop([user("one"), tool("Skill", skill="oldskill"), tool("Bash", command=TRANSITION), asst("## Phase 1 complete")])
        first = self.state()
        self.assertIn("oldskill", first["pending"])
        write_lines(self.tp, [user("two"), tool("Skill", skill="newskill"), tool("Bash", command=TRANSITION),
                              asst("## Phase 2 complete")], mode="a")
        self.run_hook({"hook_event_name": "Stop", "transcript_path": str(self.tp), "stop_hook_active": False})
        second = self.state()["pending"]
        self.assertIn("newskill", second)
        self.assertNotIn("oldskill", second)


class SessionDir(Base):
    # HOOK-CHANGE-TRIAGE 2026-12-24: phase-audit state moved to the session dir; verdict: ADDED; evidence: phase-audit-enforcer.py state_path.
    def test_pa_state_path_is_session_dir(self):
        p = M.state_path(self.root, SID)
        self.assertEqual(p, self.root / ".laiath" / "tmp" / "s" / SID[:8] / "phase-audit.json")

    def test_pa_two_sids_do_not_share_state(self):
        self.assertNotEqual(M.state_path(self.root, "sess-aaaa"), M.state_path(self.root, "sess-bbbb"))

    def test_pa_no_sid_does_not_write_nosession(self):
        self.stop(entries=[user("go"), asst("done")], session_id="")
        self.assertFalse(list(self.root.rglob("nosession.json")))
        self.assertNotIn("nosession", str(M.state_path(self.root, None)))

    def test_pa_legacy_state_read_only_fallback(self):
        old = self.root / ".laiath" / "tmp" / "phase-audit" / f"{SID}.json"
        old.parent.mkdir(parents=True)
        old.write_text(json.dumps({"offset": 5, "pending": "PHASE-AUDIT old", "ts": time.time()}), encoding="utf-8")
        out = json.loads(self.run_hook({"hook_event_name": "PostToolUse"}).stdout)["hookSpecificOutput"]
        self.assertEqual(out["additionalContext"], "PHASE-AUDIT old")
        self.assertTrue(old.is_file())


class Inject(Base):
    def _pending(self, ts=None):
        p = M.state_path(self.root, SID)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"offset": 5, "pending": "PHASE-AUDIT x", "ts": ts or time.time()}), encoding="utf-8")

    def test_pa_inject_once_on_post_tool_use(self):
        self._pending()
        r = self.run_hook({"hook_event_name": "PostToolUse"})
        out = json.loads(r.stdout)["hookSpecificOutput"]
        self.assertEqual((out["hookEventName"], out["additionalContext"]), ("PostToolUse", "PHASE-AUDIT x"))
        self.assertEqual(self.run_hook({"hook_event_name": "PostToolUse"}).stdout.strip(), "")
        self.assertEqual(self.state()["offset"], 5)

    def test_pa_inject_user_prompt_submit(self):
        self._pending()
        out = json.loads(self.run_hook({"hook_event_name": "UserPromptSubmit"}).stdout)
        self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")

    def test_pa_inject_subagent_payload_does_not_consume(self):
        self._pending()
        self.assertEqual(self.run_hook({"hook_event_name": "PostToolUse", "agent_id": "a1"}).stdout.strip(), "")
        self.assertEqual(self.state()["pending"], "PHASE-AUDIT x")

    def test_pa_inject_stale_pending_cleaned_not_injected(self):
        self._pending(ts=time.time() - 3 * 24 * 3600)
        self.assertEqual(self.run_hook({"hook_event_name": "PostToolUse"}).stdout.strip(), "")
        self.assertIsNone(self.state()["pending"])


    def test_pa_inject_end_to_end_stop_then_event(self):
        self.stop([user("go"), tool("Bash", command=TRANSITION), asst("## Phase 2 complete\nall good")])
        out = json.loads(self.run_hook({"hook_event_name": "PostToolUse"}).stdout)["hookSpecificOutput"]
        self.assertIn("PHASE-AUDIT", out["additionalContext"])
        self.assertEqual(self.run_hook({"hook_event_name": "PostToolUse"}).stdout.strip(), "")

    def test_pa_inject_no_state_prints_nothing(self):
        self.assertEqual(self.run_hook({"hook_event_name": "UserPromptSubmit"}).stdout.strip(), "")


class Settings(unittest.TestCase):
    def test_pa_settings_events_name_hook(self):
        cfg = json.loads((HOOK.parent.parent / "settings.json").read_text(encoding="utf-8"))["hooks"]
        for ev in ("Stop", "UserPromptSubmit", "PostToolUse"):
            args = [a for blk in cfg[ev] for h in blk["hooks"] for a in h.get("args", [])]
            self.assertTrue(any(a.endswith("phase-audit-enforcer.py") for a in args), ev)


if __name__ == "__main__":
    unittest.main()
