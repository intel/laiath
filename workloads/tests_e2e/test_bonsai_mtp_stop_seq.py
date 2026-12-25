#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V16 driver (task 12-10-bonsai27b-mtp-enable, WP-S1q5; RT-49/RT-59/RT-71): the stop-mode run of the shared
test_bonsai_mtp_stop.py on the sequential rotated verify route, plus the think-budget draft-cap evidence.

Wrapper, not an edit: the shared module is V08's PASSED copy. `base.specs_for` is REBOUND (base.run / exec_arm /
summarize look `specs_for` up as a module global), so mode `stop` also returns think_budget1 / think_budget2.
Prints `MTPL think_cap ...`, `MTPL seq_rollback_err=...` and `MTPL SEQ PASS|FAIL`.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bonsai_mtp_stop as base  # noqa: E402

_base_specs_for = base.specs_for
CAP_RE = re.compile(r"\[LAIATH\] think_close_draft_cap k=(\d+) draft_size=(\d+) armed=([01])")


def _specs_for_seq(mode: str) -> list:
    out = list(_base_specs_for(mode))
    if mode == "stop":
        out.append(base.spec("think_budget1", base._u(base.THINK_BUDGET[0]), 128, thinking=1))
        out.append(base.spec("think_budget2", base._u(base.THINK_BUDGET[0]), 128, thinking=2))
    return out


base.specs_for = _specs_for_seq


def parse_cap(text: str) -> dict:
    clipped = zero = armed = 0
    for m in CAP_RE.finditer(text):
        k, d, a = int(m.group(1)), int(m.group(2)), m.group(3)
        if k == 0:
            zero += 1
        elif k < d:
            clipped += 1
        if a == "1":
            armed += 1
    return {
        "clipped": clipped, "zero": zero, "armed": armed,
        "rollback_err": text.count("ERROR seq rotated verify rollback"),
        "cannot_rollback": text.count("cannot rollback"),
    }


def verdict(rc: int, c: dict):
    if rc != 0:
        return False, f"base_rc={rc}"
    if c["clipped"] + c["zero"] < 1:
        return False, "no_cap_line"
    if c["rollback_err"] != 0:
        return False, "seq_rollback_err"
    if c["cannot_rollback"] != 0:
        return False, "cannot_rollback"
    return True, ""


def selftest() -> int:
    log = ("[LAIATH] think_close_draft_cap k=1 draft_size=2 armed=0\n"
           "[LAIATH] think_close_draft_cap k=1 draft_size=3 armed=0\n"
           "[LAIATH] think_close_draft_cap k=0 draft_size=2 armed=0\n"
           "[LAIATH] think_close_draft_cap k=0 draft_size=2 armed=1\n"
           "ERROR seq rotated verify rollback failed\n")
    c = parse_cap(log)
    assert (c["clipped"], c["zero"], c["armed"], c["rollback_err"], c["cannot_rollback"]) == (2, 2, 1, 1, 0), c
    assert not verdict(0, c)[0]
    assert verdict(0, {**c, "rollback_err": 0})[0]
    assert not verdict(0, {**c, "rollback_err": 0, "cannot_rollback": 1})[0]
    assert not verdict(0, {"clipped": 0, "zero": 0, "armed": 0, "rollback_err": 0, "cannot_rollback": 0})[0]
    ids = [sp["id"] for sp in base.specs_for("stop")]
    assert "think_budget1" in ids and "think_budget2" in ids
    assert all(i in ids for i in base.STOP_IDS)
    print("MTPL SEQ SELFTEST PASS")
    return 0


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=base.MODES)
    ap.add_argument("--gguf")
    ap.add_argument("--out")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--pool-blocks", type=int, default=0)
    ap.add_argument("--port", type=int, default=base.DEFAULT_PORT)
    ap.add_argument("--exe", default=str(base.DEFAULT_EXE))
    ap.add_argument("--rot-verify", choices=("batched", "seq"), default="batched")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.mode and args.gguf and args.out):
        ap.error("--mode, --gguf and --out are required (or --selftest)")
    if not args.max_ctx:
        args.max_ctx = 16384 if args.mode == "long" else 8192
    rc = base.run(args)
    if rc == 3:
        return 3
    try:
        text = (Path(args.out) / "mtp" / "server.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    c = parse_cap(text)
    print(f"MTPL think_cap clipped={c['clipped']} zero={c['zero']} armed={c['armed']}")
    print(f"MTPL seq_rollback_err={c['rollback_err']} cannot_rollback={c['cannot_rollback']}")
    ok, reason = verdict(rc, c)
    print("MTPL SEQ PASS" if ok else f"MTPL SEQ FAIL reason={reason}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
