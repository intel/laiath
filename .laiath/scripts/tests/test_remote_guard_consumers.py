# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_status._remote_rc_outcome: ssh rc 255 is infra-interrupted only with transport evidence (R21 R31)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import validation_status as vs  # noqa: E402

SSH_LINE = "ssh: connect to host box port 22: Connection refused\n"
WRAP = "/x/remote_wrapper.sh"


def _o(exit_code=255, timed_out=False, outcome="FAIL", out="", after_rc=None, machine="gpu", wrapper=WRAP):
    return vs._remote_rc_outcome(machine, wrapper, exit_code, timed_out, outcome, out, after_rc)


def test_remote_rc255_infra_interrupted() -> None:
    assert _o(out=SSH_LINE) == ("INCONCLUSIVE", "infra-interrupted")
    assert _o(out="log\nINFRA infra-interrupted\n") == ("INCONCLUSIVE", "infra-interrupted")
    assert _o(out="no transport line", after_rc=255) == ("INCONCLUSIVE", "infra-interrupted")
    for line in ("client_loop: send disconnect: Broken pipe", "packet_write_wait: Connection to 1.2.3.4 port 22",
                 "Connection reset by 1.2.3.4", "kex_exchange_identification: read: x"):
        assert _o(out=line) == ("INCONCLUSIVE", "infra-interrupted"), line
    # exec=local and other exit codes keep FAIL
    assert _o(out=SSH_LINE, wrapper="local") == ("FAIL", None)
    assert _o(out=SSH_LINE, exit_code=1) == ("FAIL", None)
    assert _o(out=SSH_LINE, machine="local") == ("FAIL", None)
    assert _o(out=SSH_LINE, timed_out=True) == ("FAIL", None)


def test_remote_rc255_keeps_fail_when_reachable_or_real_failure() -> None:
    # reachable box (after-check rc 0), no ssh transport line: the case itself exited 255
    assert _o(out="case says bye", after_rc=0) == ("FAIL", None)
    assert _o(out="case says bye", after_rc=None) == ("FAIL", None)
    # a real-failure signature wins over a transport line and over an after-check 255
    assert _o(out="test result: FAILED. 1 failed\n" + SSH_LINE, after_rc=255) == ("FAIL", None)
    assert _o(out="thread 'x' panicked at src/lib.rs:1", after_rc=255) == ("FAIL", None)
    # already INCONCLUSIVE / PASS outcomes are untouched
    assert _o(out=SSH_LINE, outcome="PASS") == ("PASS", None)
    assert _o(out=SSH_LINE, outcome="INCONCLUSIVE") == ("INCONCLUSIVE", None)
