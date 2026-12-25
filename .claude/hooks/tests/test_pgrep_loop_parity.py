#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Parity test between bash-background-guard.self_matching_pgrep_loop and
telemetry_forensics._is_self_matching_pgrep_loop (F16).

Run with:
    python3 .claude/hooks/tests/test_pgrep_loop_parity.py -v
    python3 .claude/hooks/tests/run_tests.py --file test_pgrep_loop_parity.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = HERE
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import load_hook  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(TESTS_DIR, "..", "..", ".."))
TELEMETRY_FORENSICS_PATH = os.path.join(
    REPO_ROOT, "skills", "governance", "telemetry-forensics", "scripts", "telemetry_forensics.py"
)


def _load_telemetry_forensics():
    spec = importlib.util.spec_from_file_location("telemetry_forensics_parity", TELEMETRY_FORENSICS_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CORPUS: list[tuple[bool, str, str]] = [
    # Self-matching loops (expected True)
    (True, "until_basic", 'until ! pgrep -f "cargo build --release" >/dev/null; do sleep 5; done'),
    (True, "for_seq_or_break", 'for i in $(seq 1 28); do pgrep -f "cargo test --package laiath-engine" >/dev/null || break; sleep 5; done'),
    (True, "while_combined_af", "while pgrep -af 'laiath-api' >/dev/null; do sleep 2; done"),
    (True, "flag_a_then_f", 'until ! pgrep -a -f "cargo build"; do sleep 5; done'),
    (True, "short_val_u_then_f", 'until ! pgrep -u root -f "cargo build"; do sleep 5; done'),
    (True, "short_val_u_cmdsub_then_f", 'until ! pgrep -u $(id -u) -f "cargo build" >/dev/null; do sleep 5; done'),
    (True, "long_uid_long_full", 'until ! pgrep --uid root --full "cargo build"; do sleep 5; done'),
    (True, "short_val_r_then_f", 'while pgrep -r R,S -f "cargo build"; do sleep 5; done'),
    (True, "long_runstates_signal_then_f", 'while pgrep --runstates R,S --signal 0 -f "cargo build"; do sleep 5; done'),
    (True, "trailing_f_after_pattern", 'while pgrep "cargo build" -f; do sleep 5; done'),
    (True, "env_timeout_wrappers", 'until ! env LC_ALL=C timeout 2 pgrep -f "cargo build"; do sleep 5; done'),
    (True, "time_nohup_command_wrappers", 'while time nohup command -- pgrep -f "cargo build"; do sleep 5; done'),
    (True, "nice_wrapper", 'while nice -n 5 pgrep -f "cargo build"; do sleep 5; done'),
    (True, "absolute_path_pgrep", 'while /usr/bin/pgrep -f "cargo build"; do sleep 5; done'),
    (True, "redir_space_stdout", 'while pgrep -f "cargo build" > /dev/null; do sleep 5; done'),
    (True, "redir_space_stderr", 'while pgrep -f "cargo build" 2> /dev/null; do sleep 5; done'),
    (True, "redir_amp_gt_before_opts", 'while pgrep &>/dev/null -f "cargo build"; do sleep 5; done'),
    (True, "redir_amp_gt_space_before_opts", 'while pgrep &> /dev/null -f "cargo build"; do sleep 5; done'),
    (True, "redir_close_fd_before_opts", 'while pgrep 2>&- -f "cargo build" >/dev/null; do sleep 5; done'),
    (True, "double_dash_before_pattern", 'while pgrep -f -- "cargo build"; do sleep 5; done'),
    # Non-self-matching / honest commands (expected False)
    # Inside double quotes, bash unescapes \$ to $, so pgrep receives ERE cargo$build ($ anchor -> no self-match).
    (False, "escaped_dollar_in_pattern", r'while pgrep -f "cargo\$build"; do sleep 5; done'),
    (False, "empty_command", ""),
    (False, "no_loop_keyword", 'pgrep -f "cargo build --release" || true'),
    (False, "no_sleep_keyword", 'while pgrep -f "cargo build" >/dev/null; do echo busy; done'),
    (False, "bracket_trick_first_char", 'until ! pgrep -f "[c]argo build --release" >/dev/null; do sleep 5; done'),
    (False, "caret_anchored", 'until ! pgrep -f "^cargo build --release" >/dev/null; do sleep 5; done'),
    (False, "dollar_anchored", 'until ! pgrep -f "cargo$" >/dev/null; do sleep 5; done'),
    (False, "var_expansion_in_pattern", 'TARGET="[c]argo"; until ! pgrep -f "$TARGET" >/dev/null; do sleep 5; done'),
    (False, "single_char_pattern", 'while pgrep -f a; do sleep 1; done'),
    (False, "exact_flag_x", 'until ! pgrep -f -x "cargo build"; do sleep 5; done'),
    (False, "ignore_ancestors_short_separate", 'while pgrep -A -f "cargo build" >/dev/null; do sleep 5; done'),
    (False, "ignore_ancestors_short_combined", 'while pgrep -Af "cargo build" > /dev/null; do sleep 5; done'),
    (False, "ignore_ancestors_long", 'while pgrep --ignore-ancestors -f "cargo build" >/dev/null; do sleep 5; done'),
    (False, "inverse_short", 'while pgrep -v -f "cargo build" >/dev/null; do sleep 5; done'),
    (False, "inverse_long", 'while pgrep --inverse -f "cargo build" >/dev/null; do sleep 5; done'),
    (False, "help_noop", 'while pgrep --help -f "cargo build" >/dev/null; do sleep 5; done'),
    (False, "version_noop", 'while pgrep -V -f "cargo build" >/dev/null; do sleep 5; done'),
    (False, "exact_with_r_val", 'while pgrep -f -r R,S -x "cargo build"; do sleep 5; done'),
    (False, "trailing_exact_x", 'while pgrep -f "cargo build" -x; do sleep 5; done'),
    (False, "pgrep_as_arg_to_echo", 'for f in a b; do echo pgrep -f "cargo build"; sleep 1; done'),
    (False, "command_v_pgrep", 'while command -v pgrep >/dev/null; do echo ok; sleep 1; break; done'),
    (False, "no_full_flag_x_only", 'until ! pgrep -x "cargo" >/dev/null; do sleep 5; done'),
    (False, "u_attached_arg_no_f", 'until ! pgrep -ufoo "cargo build"; do sleep 5; done'),
    (False, "missing_val_for_u", 'while pgrep -f -u; do sleep 5; done'),
    (False, "extra_positional_arg", 'while pgrep -f "cargo build" extra; do sleep 5; done'),
    (False, "comment_hides_pgrep", 'python3 -c "for x in range(3): time.sleep(1)" # pgrep -f "cargo build"'),
    (False, "comment_hides_loop", 'ls # while pgrep -f "cargo build"; do sleep 5; done'),
    (False, "heredoc_hides_loop", "cat <<'EOF' > s.sh\nuntil ! pgrep -f \"cargo build\"; do sleep 5; done\nEOF\nls"),
    (False, "pid_kill_zero", 'while kill -0 "$PID" 2>/dev/null; do sleep 5; done'),
    (False, "beyond_parse_window", ("echo ok; " * 2500) + 'while pgrep -f "cargo build"; do sleep 5; done'),
]


class PgrepLoopParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = load_hook("bash-background-guard.py")
        cls.tf = _load_telemetry_forensics()

    def test_detector_verdicts_match_across_corpus(self):
        for expected, label, cmd in CORPUS:
            with self.subTest(label=label):
                guard_verdict = bool(self.guard.self_matching_pgrep_loop(cmd))
                tf_verdict = bool(self.tf._is_self_matching_pgrep_loop(cmd))
                self.assertEqual(
                    guard_verdict,
                    tf_verdict,
                    f"parity mismatch on {label!r}: guard={guard_verdict}, tf={tf_verdict}",
                )
                self.assertIs(guard_verdict, expected, f"unexpected verdict on {label!r}: {cmd!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
