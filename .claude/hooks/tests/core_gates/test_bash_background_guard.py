#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
bash-background-guard.py (issue I-09): a Bash command that starts a detached job with nohup, setsid, disown or a bare
`&` is denied unless the call sets run_in_background; honest commands never are.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_bash_background_guard.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, SNAPSHOT_DIR, load_hook  # noqa: E402

HOOK_FILE = "bash-background-guard.py"


def _run(command, tool_name="Bash", **tool_extra):
    """Run the hook as Claude Code does (own process, stdin JSON); return (exit code, stdout, stderr)."""
    payload = {"hook_event_name": "PreToolUse", "session_id": "bg-guard-test", "tool_name": tool_name,
               "tool_input": {"command": command, **tool_extra}}
    r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, HOOK_FILE)], input=json.dumps(payload).encode(),
                       capture_output=True, timeout=30,
                       env={**os.environ, "LAIATH_HOOK_ERROR_LOG": os.devnull, "CLAUDE_PROJECT_DIR": ""})
    return r.returncode, r.stdout.decode(), r.stderr.decode()


def _denied(command, tool_name="Bash", **extra):
    rc, out, _e = _run(command, tool_name=tool_name, **extra)
    if rc != 0 or not out.strip():
        return None
    return json.loads(out)["hookSpecificOutput"]


class DeniedDetachedJobs(unittest.TestCase):
    def test_each_detach_form_is_denied_with_the_fix(self):
        cases = {
            "nohup": "nohup python3 run.py > out.log 2>&1",
            "setsid": "setsid ./job.sh",
            "disown": "disown",
            "a trailing &": "sleep 30 &",
            "a trailing & (no space)": "make -j8&",
            "a trailing & after a redirect": "./sweep.sh > log.txt 2>&1 &",
            "a trailing & before another line": "make -j8 &\necho started",
            "nohup after env words": "FOO=1 BAR=2 nohup ./job.sh",
            "nohup after &&": "cd build && nohup ./job.sh",
            "setsid after a pipe segment": "echo go; setsid ./job.sh",
        }
        for label, cmd in cases.items():
            with self.subTest(label):
                d = _denied(cmd)
                self.assertIsNotNone(d, cmd)
                self.assertEqual(d["permissionDecision"], "deny")
                self.assertIn("run_in_background", d["permissionDecisionReason"])
                self.assertIn("Monitor", d["permissionDecisionReason"])
                self.assertIn("TaskStop", d["permissionDecisionReason"])

    def test_deny_text_names_the_matched_form(self):
        self.assertIn("nohup", _denied("nohup x")["permissionDecisionReason"].split("\n")[0])
        self.assertIn("setsid", _denied("setsid x")["permissionDecisionReason"].split("\n")[0])
        self.assertIn("trailing &", _denied("x &")["permissionDecisionReason"].split("\n")[0])

    def test_deny_text_follows_the_message_contract(self):
        m = load_hook(HOOK_FILE)
        t = m.build_deny_text("nohup")
        lines = t.split("\n")
        self.assertRegex(lines[0], r"^bash-background-guard: denied \(detached-job\) — ")
        self.assertTrue(lines[1].startswith("NEXT: "))
        self.assertTrue(any(ln.startswith("STOP: ") for ln in lines))
        self.assertLessEqual(len(t.encode("utf-8")), 1300)
        self.assertTrue(all(len(ln.encode("utf-8")) <= 400 for ln in lines))


class DebugAgentDetachedDenyText(unittest.TestCase):
    """The detached-job deny text must not send the debug agent type to run_in_background (barred for it)."""

    def _run_as(self, atype, command="nohup ./job.sh"):
        payload = {"hook_event_name": "PreToolUse", "session_id": "bg-guard-test", "tool_name": "Bash",
                   "tool_input": {"command": command}}
        if atype:
            payload["agent_id"], payload["agent_type"] = "A1", atype
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, HOOK_FILE)], input=json.dumps(payload).encode(),
                           capture_output=True, timeout=30,
                           env={**os.environ, "LAIATH_HOOK_ERROR_LOG": os.devnull, "CLAUDE_PROJECT_DIR": ""})
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return json.loads(r.stdout.decode())["hookSpecificOutput"]

    def test_debug_text_names_foreground_and_detach_wait_not_run_in_background(self):
        d = self._run_as("debug")
        self.assertEqual(d["permissionDecision"], "deny")
        r = d["permissionDecisionReason"]
        self.assertIn("foreground", r)
        self.assertIn("--detach", r)
        self.assertIn("wait", r)
        nxt = [ln for ln in r.split("\n") if ln.startswith("NEXT: ")][0]
        self.assertNotIn("run_in_background", nxt)
        self.assertNotIn("Monitor", nxt)

    def test_debug_pgrep_loop_text_does_not_send_debug_to_run_in_background(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: bash-background-guard.py build_pgrep_deny_text;
        # failure was "the pgrep wait-loop deny told the debug agent to rely on run_in_background, which the same guard bars for it";
        # verdict: HOOK-WRONG; evidence: build_debug_bg_deny_text denies run_in_background for debug and debug.md forbids it and kill -0 loops; action: debug text names a graph entry instead.
        cmd = 'until ! pgrep -f "cargo build" >/dev/null; do sleep 5; done'
        d = self._run_as("debug", cmd)
        self.assertEqual(d["permissionDecision"], "deny")
        r = d["permissionDecisionReason"]
        lines = r.split("\n")
        self.assertIn("self-matching-pgrep-loop", lines[0])
        nxt = [ln for ln in lines if ln.startswith("NEXT: ")][0]
        self.assertIn("barred for the debug agent", nxt)
        self.assertIn("debug-graph", nxt)
        self.assertNotIn("rely on run_in_background", r)
        self.assertNotIn("kill -0", r)
        self.assertLessEqual(len(r.encode("utf-8")), 1300)
        self.assertTrue(all(len(ln.encode("utf-8")) <= 400 for ln in lines))

    def test_main_and_other_agents_keep_the_pgrep_loop_text(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: bash-background-guard.py build_pgrep_deny_text;
        # failure was "none; control for the debug-only pgrep text so other agent types are unchanged";
        # verdict: TEST-WRONG; evidence: build_pgrep_deny_text(pat) default debug_agent=False keeps the original NEXT line; action: test added.
        cmd = 'until ! pgrep -f "cargo build" >/dev/null; do sleep 5; done'
        for atype in (None, "implement", "runner"):
            with self.subTest(atype):
                r = self._run_as(atype, cmd)["permissionDecisionReason"]
                self.assertIn("rely on run_in_background completion wake-up", r)

    def test_other_agents_and_main_keep_the_original_text(self):
        m = load_hook(HOOK_FILE)
        for atype in (None, "implement", "runner"):
            with self.subTest(atype):
                d = self._run_as(atype)
                self.assertEqual(d["permissionDecision"], "deny")
                self.assertEqual(d["permissionDecisionReason"].split("\n", 1)[1], m.build_deny_text("nohup", False, atype is not None).split("\n", 1)[1])
                self.assertIn("run_in_background", d["permissionDecisionReason"])

    def test_debug_decision_unchanged_and_text_within_contract(self):
        m = load_hook(HOOK_FILE)
        t = m.build_deny_text("nohup", True)
        self.assertLessEqual(len(t.encode("utf-8")), 1300)
        self.assertTrue(all(len(ln.encode("utf-8")) <= 400 for ln in t.split("\n")))
        self.assertIsNone(_denied("echo hi && ls"))


class HonestCommandsPass(unittest.TestCase):
    def _assert_pass(self, command, **extra):
        rc, out, _e = _run(command, **extra)
        self.assertEqual((rc, out.strip()), (0, ""), command)

    def test_double_ampersand_is_not_a_background_job(self):
        self._assert_pass("cd build && make -j8 && ./run.sh")

    def test_redirect_forms_are_not_a_background_job(self):
        for cmd in ("./run.sh 2>&1", "./run.sh 2>&1 | tail -n 5", "./run.sh &> out.log", "./run.sh &>> out.log",
                    "echo err >&2", "cat <&3", "make |& tee build.log"):
            with self.subTest(cmd):
                self._assert_pass(cmd)

    def test_ampersand_and_words_inside_quotes_pass(self):
        for cmd in ("echo 'a & b'", 'echo "nohup x &"', "git commit -m 'fix a & b'", 'git commit -m "setsid & disown notes"',
                    "grep -n 'nohup' file.txt", "printf '%s\\n' \"x & y\""):
            with self.subTest(cmd):
                self._assert_pass(cmd)

    def test_here_document_body_passes(self):
        self._assert_pass("cat <<'EOF' > notes.txt\nrun a & b\nnohup is banned\nEOF\nls")

    def test_comment_and_escaped_ampersand_pass(self):
        self._assert_pass("ls  # run later & done")
        self._assert_pass("echo a \\& b")

    def test_detach_words_as_arguments_pass(self):
        for cmd in ("grep nohup file.txt", "echo nohup setsid disown", "man setsid"):
            with self.subTest(cmd):
                self._assert_pass(cmd)

    def test_run_in_background_passes_any_command(self):
        for flag in (True, "true"):
            with self.subTest(flag):
                self._assert_pass("nohup ./job.sh &", run_in_background=flag)
        self.assertIsNotNone(_denied("nohup ./job.sh &", run_in_background=False))

    def test_other_tools_and_bad_input_pass(self):
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, HOOK_FILE)],
                           input=json.dumps({"tool_name": "Read", "tool_input": {"command": "nohup x &"}}).encode(),
                           capture_output=True, timeout=30)
        self.assertEqual((r.returncode, r.stdout), (0, b""))
        # unreadable input: the call proceeds (exit 0, no deny) with the visible HOOK-ERROR signal of the adoption pattern
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, HOOK_FILE)], input=b"not json",
                           capture_output=True, timeout=30, env={**os.environ, "LAIATH_HOOK_ERROR_LOG": os.devnull})
        self.assertEqual(r.returncode, 0)
        self.assertIn(b"HOOK-ERROR", r.stdout)
        self.assertNotIn(b"permissionDecision", r.stdout)


class Registration(unittest.TestCase):
    def test_settings_register_the_guard_on_bash_in_exec_form(self):
        with open(os.path.join(SNAPSHOT_DIR, ".claude", "settings.json"), encoding="utf-8") as fh:
            groups = json.load(fh)["hooks"]["PreToolUse"]
        found = [h for g in groups if g.get("matcher") == "Bash" for h in g["hooks"]
                 if h.get("args") and h["args"][-1].endswith("/" + HOOK_FILE)]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["command"], "python")
        self.assertEqual(found[0]["args"][:2], ["-I", "-S"])
        self.assertTrue(found[0]["args"][-1].startswith("${CLAUDE_PROJECT_DIR}"))

    def test_hook_file_has_no_third_party_import(self):
        with open(os.path.join(HOOKS_DIR, HOOK_FILE), encoding="utf-8") as fh:
            src = fh.read()
        self.assertFalse(re.search(r"^\s*(?:import|from)\s+(?:yaml|requests)\b", src, re.M))

    def test_settings_register_the_guard_on_monitor_in_exec_form(self):
        with open(os.path.join(SNAPSHOT_DIR, ".claude", "settings.json"), encoding="utf-8") as fh:
            groups = json.load(fh)["hooks"]["PreToolUse"]
        found = [h for g in groups if g.get("matcher") == "Monitor" for h in g["hooks"]
                 if h.get("args") and h["args"][-1].endswith("/" + HOOK_FILE)]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["command"], "python")
        self.assertEqual(found[0]["args"][:2], ["-I", "-S"])
        self.assertTrue(found[0]["args"][-1].startswith("${CLAUDE_PROJECT_DIR}"))


class SelfMatchingPgrepLoops(unittest.TestCase):
    def test_bash_fg_bg_and_monitor_self_matching_pgrep_f_loops_are_denied(self):
        cases = [
            ("Bash", {}, 'for i in $(seq 1 28); do pgrep -f "cargo test --package laiath-engine" >/dev/null || break; sleep 5; done'),
            ("Bash", {"run_in_background": True}, 'until ! pgrep -f "cargo build --release" >/dev/null; do sleep 5; done; echo DONE'),
            ("Bash", {}, "while pgrep -af 'laiath-api' >/dev/null; do sleep 2; done"),
            ("Bash", {}, 'until ! pgrep -u root -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! pgrep -a -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! pgrep --uid root --full "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! pgrep -u $(id -u) -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -r R,S -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep --runstates R,S --signal 0 -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep "cargo build" -f >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! env LC_ALL=C timeout 2 pgrep -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -f "cargo build" > /dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -f "cargo build" 2> /dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep &>/dev/null -f "cargo build"; do sleep 5; done'),
            ("Bash", {}, 'while pgrep &> /dev/null -f "cargo build"; do sleep 5; done'),
            ("Bash", {}, 'while pgrep 2>&- -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Monitor", {}, 'until ! pgrep -f "cargo build --release" >/dev/null; do sleep 5; done; echo BUILD_DONE'),
        ]
        for tool, extra, cmd in cases:
            with self.subTest((tool, cmd)):
                d = _denied(cmd, tool_name=tool, **extra)
                self.assertIsNotNone(d, (tool, cmd))
                self.assertEqual(d["permissionDecision"], "deny")
                reason = d["permissionDecisionReason"]
                lines = reason.split("\n")
                self.assertRegex(lines[0], r"^bash-background-guard: denied \(self-matching-pgrep-loop\) — ")
                self.assertTrue(lines[1].startswith("NEXT: "))
                self.assertTrue(any(ln.startswith("STOP: ") for ln in lines))
                self.assertLessEqual(len(reason.encode("utf-8")), 1300)
                self.assertTrue(all(len(ln.encode("utf-8")) <= 400 for ln in lines))

    def test_honest_waiting_and_non_self_matching_patterns_pass(self):
        honest = [
            ("Bash", {}, 'until ! pgrep -f "[c]argo build --release" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! pgrep -f "^cargo build --release" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! pgrep -f "cargo$" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'TARGET="[c]argo"; until ! pgrep -f "$TARGET" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! pgrep -f -x "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -f -r R,S -x "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -f "cargo build" -x >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -A -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -Af "cargo build" > /dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep --ignore-ancestors -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep -v -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while pgrep --inverse -f "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'for f in a b; do echo pgrep -f "cargo build"; sleep 1; done'),
            ("Bash", {}, 'while command -v pgrep >/dev/null; do echo ok; sleep 1; break; done'),
            ("Bash", {}, 'until ! pgrep -ufoo "cargo build" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'until ! pgrep -x "cargo" >/dev/null; do sleep 5; done'),
            ("Bash", {}, 'while kill -0 "$PID" 2>/dev/null; do sleep 5; done'),
            ("Bash", {}, 'pgrep -f "cargo build --release" || true'),
            ("Bash", {}, "cat <<'EOF' > s.sh\nuntil ! pgrep -f \"cargo build\"; do sleep 5; done\nEOF\nls"),
            ("Bash", {}, 'ls # while pgrep -f "cargo build"; do sleep 5; done'),
            ("Bash", {}, 'python3 -c "for x in range(3): time.sleep(1)" # pgrep -f "cargo build"'),
            ("Monitor", {}, "tail -n 20 -f build.log &"),
        ]
        for tool, extra, cmd in honest:
            with self.subTest((tool, cmd)):
                rc, out, _e = _run(cmd, tool_name=tool, **extra)
                self.assertEqual((rc, out.strip()), (0, ""), (tool, cmd))


class P3NestedPgrepLoopAndSubagentHint(unittest.TestCase):
    def test_p3_50v_nested_pgrep_loop_denied(self):
        for cmd in ("ssh host 'until pgrep -f cargo-build-x >/dev/null; do sleep 5; done'",
                    "bash -c 'until pgrep -f cargo-build-x >/dev/null; do sleep 5; done'",
                    'ssh -p 22 host "while pgrep -f cargo-build-x; do sleep 2; done"'):
            with self.subTest(cmd):
                d = _denied(cmd)
                self.assertIsNotNone(d, cmd)
                self.assertIn("self-matching-pgrep-loop", d["permissionDecisionReason"])

    def test_p3_50v_nested_negatives_allowed(self):
        for cmd in ("ssh host 'until pgrep -f [c]argo-build-x >/dev/null; do sleep 5; done'",
                    "ssh host 'ls'",
                    "ssh host 'pgrep -f x'",
                    "ssh host 'until pgrep cargo-build-x >/dev/null; do sleep 5; done'",
                    "ssh host 'until pgrep -f cargo-build-x >/dev/null; do :; done'",
                    "ssh host 'while true; do sleep 5; done'"):
            with self.subTest(cmd):
                self.assertIsNone(_denied(cmd), cmd)

    def test_p3_g09_subagent_detached_text_has_no_monitor(self):
        h = DebugAgentDetachedDenyText()
        sub = h._run_as("implement")["permissionDecisionReason"]
        self.assertNotIn("Monitor", sub)
        self.assertIn("end your turn", sub)
        self.assertIn("Monitor", h._run_as(None)["permissionDecisionReason"])


class StdinBlockingBackground(unittest.TestCase):
    """A background shell's stdin never ends: a bare `cat` or `read` waits forever, so the call is denied."""

    def test_bare_cat_and_read_denied_in_background(self):
        for cmd in ("cat", "cat -n", "cat > /dev/null; echo done", "read x", "echo a; read x",
                    "cat > /dev/null; python3 -I - <<'E'\nprint(1)\nE",
                    "cat 2>&1", "timeout 5 cat", "timeout -k 1 5 cat 2>&1", "env A=1 cat"):
            with self.subTest(cmd):
                d = _denied(cmd, run_in_background=True)
                self.assertIsNotNone(d, cmd)
                r = d["permissionDecisionReason"]
                self.assertIn("stdin-blocking-background", r)
                self.assertIn("< /dev/null", r)
                self.assertIn("heredoc", r)

    def test_honest_stdin_forms_pass_in_background(self):
        for cmd in ("cat file.txt", "cat <<E\nhi\nE", "echo x | cat", "cat < file.txt", "cat > out.txt <<E\nhi\nE",
                    "cat a b > c", "read -t 5 x", "read x < file", "while read l; do echo $l; done < f",
                    "ls | cat -n", "timeout 5 cat file", "cat file 2>&1", "timeout 5 cat < f", "env A=1 cat file"):
            with self.subTest(cmd):
                self.assertIsNone(_denied(cmd, run_in_background=True), cmd)

    def test_foreground_is_never_denied(self):
        for cmd in ("cat", "cat -n", "read x", "cat > /dev/null; ls"):
            with self.subTest(cmd):
                rc, out, _e = _run(cmd)
                self.assertEqual((rc, out.strip()), (0, ""), cmd)

    def test_positive_control_mutated_command_passes(self):
        # the denied command with stdin redirected must pass: shows the deny is the bare stdin read, not the call shape
        self.assertIsNotNone(_denied("cat", run_in_background=True))
        self.assertIsNone(_denied("cat < /dev/null", run_in_background=True))


class UnboundedPollingLoops(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE 2026-12-23 new deny forms (unbounded sleep loop, ssh loop without ConnectTimeout) verdict: ADDED
    def test_unbounded_sleep_loop_is_denied(self):
        for cmd in ("while true; do sleep 5; done", "until [ -f done.flag ]; do sleep 2; done",
                    "while ! grep -q ok run.log; do sleep 10; done"):
            with self.subTest(cmd):
                d = _denied(cmd)
                self.assertIsNotNone(d, cmd)
                self.assertIn("unbounded-sleep-loop", d["permissionDecisionReason"])

    def test_ssh_loop_without_connect_timeout_is_denied(self):
        for cmd in ("for h in a b; do ssh -o BatchMode=yes $h uptime; done",
                    "for i in 1 2 3; do ssh box 'ls'; sleep 1; done"):
            with self.subTest(cmd):
                d = _denied(cmd)
                self.assertIsNotNone(d, cmd)
                self.assertIn("ssh-no-connect-timeout", d["permissionDecisionReason"])

    def test_bounded_loops_pass(self):
        for cmd in ("for i in $(seq 1 30); do sleep 5; done",
                    "end=$((SECONDS+120)); while [ $SECONDS -lt $end ]; do sleep 2; done",
                    "while true; do sleep 5; [ -f f ] && break; done",
                    "timeout 100 bash -c 'while true; do sleep 1; done'",
                    "for h in a b; do ssh -o BatchMode=yes -o ConnectTimeout=10 $h uptime; done",
                    "ssh -o ConnectTimeout=10 host uptime",
                    "echo 'while true; do sleep 1; done'",
                    "while kill -0 \"$PID\"; do sleep 1; done"):
            with self.subTest(cmd):
                self.assertIsNone(_denied(cmd), cmd)

    def test_finite_loops_and_trailing_commands_pass(self):
        for cmd in ("while read l; do echo $l; sleep 1; done < list.txt",
                    "while IFS= read -r l; do foo; done < f; sleep 1",
                    "git log | while read c; do git show $c; done; ssh -o ConnectTimeout=5 h x"):
            with self.subTest(cmd):
                self.assertIsNone(_denied(cmd), cmd)

    def test_positive_control_adding_a_bound_passes(self):
        self.assertIsNotNone(_denied("while true; do sleep 5; done"))
        self.assertIsNone(_denied("n=0; while true; do sleep 5; n=$((n+1)); [ $n -ge 3 ] && break; done"))
        self.assertIsNotNone(_denied("for h in a; do ssh $h uptime; done"))
        self.assertIsNone(_denied("for h in a; do ssh -o ConnectTimeout=10 $h uptime; done"))


if __name__ == "__main__":
    unittest.main()
