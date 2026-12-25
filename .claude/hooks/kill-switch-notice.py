#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SessionStart and UserPromptSubmit hook: kill-switch notices for main (registered in `.claude/settings.json`).

Three notices, each once per session, as `additionalContext` only (no `systemMessage` copy):
  - Gate enabled again: a slice (or `*`) of `.laiath/.claim-gates-off` honoured at an earlier firing of this
    session is no longer honoured (the line was removed or its expiry passed). One line names the slice. Silent while the
    claim-audit mode is `off` (no claim gate runs then, like the seal-key hook); a switch that ended before the session's first
    firing is not announced.
  - Over-cap line: a well formed line of the flag file whose expiry is more than `kill_switch_max_ahead_s` (4 h) ahead.
    The reader ignores it (the gates stay on); the notice names file, line number, value and cap.
  - Line past the reader limit: the reader reads only the first `KILL_SWITCH_LINES_MAX` (32) lines of the flag file, so a later
    line is ignored (the gate stays on). A line past the limit that is well formed with a finite FUTURE expiry is warned about
    (the notice says it is ignored and names the limit); blank, garbage and expired lines past the limit stay silent. A line past
    the limit that also exceeds the time horizon gets this notice only.

State: `<ledger dir>/gate-notice.<session>.json` (`active` map slice -> value, `said` keys, `mode` the last claim-audit mode
recorded), written only when it changes.
A headless `claim_funnel.py flag` call, which writes the flag file, also leaves one row in the session's approvals record; this
hook neither reads nor writes that record.
Reads the flag file only (never writes it). It writes the session ledger in one case: when the effective claim-audit mode
(`L.claim_mode`) differs from the state's `mode` (first firing of a session included) it appends one `audit_mode {mode, source}`
row, and for mode `off` also `hold_expired {cause: mode_off}` + `gate_released` rows for every open step hold. Prints nothing for
the mode. Silent when there is nothing to say. Stdlib only.
Fails open: any exception prints nothing.
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STATE_MAX_BYTES = 64 * 1024
SAID_MAX = 100
EVENTS = ("SessionStart", "UserPromptSubmit")


def scan(text, now, horizon, slice_ok, cap, session=None):
    """`(active, over, skipped)` of the flag file text: `active` maps slice token -> value for each line that is honoured now
    (well formed, expiry in the future and at most `horizon` ahead); `over` lists `(line number, value)` of each well
    formed line within the first `cap` lines whose expiry is more than `horizon` ahead; `skipped` lists `(line number, value)` of
    each well formed line past line `cap` (ignored by the reader) whose expiry is in the future. A line is
    `<slice>:<expiry>[:<sid>]`; a line bound to a session other than `session` is skipped (it never switches this session's gates
    off, so it gives no notice), an unbound line or one bound to `session` counts. Pure."""
    import math
    active, over, skipped = {}, [], []
    for n, raw in enumerate(text.splitlines(), 1):
        val = raw.strip()
        if not val:
            continue
        parts = val.split(":")
        if len(parts) == 3:
            who, exp, bound = parts
        else:
            who, _, exp = val.rpartition(":")
            bound = None
        if bound is not None and not re.match(r"^[A-Za-z0-9_-]{1,64}$", bound):   # the reader's _KS_SID_RE: such a line is invalid
            continue
        try:
            expiry = float(exp)
        except ValueError:
            continue
        if not math.isfinite(expiry) or not slice_ok(who):
            continue
        if bound is not None and session is not None and bound != str(session) and bound != re.sub(r"[^A-Za-z0-9_-]", "_", str(session))[:64]:
            continue
        if n > cap:
            if expiry > now:
                skipped.append((n, val))
        elif expiry > now + horizon:
            over.append((n, val))
        elif expiry > now:
            active.setdefault(who, val)
    return active, over, skipped


def notices(prev_active, said, active, over, horizon, skipped=(), cap=32, announce_end=True):
    """The notice lines not yet said and the new `said` list; `announce_end` False leaves the enabled-again notice out. Pure."""
    said = list(said)
    lines = []
    if announce_end:
        for who, val in prev_active.items():
            key = f"enabled:{val}"
            if who not in active and key not in said:
                what = "all claim gates (`*`)" if who == "*" else f"claim gate slice {who}"
                lines.append(f"[kill-switch-notice] {what} is enabled again: the bypass line `{val}` of .laiath/.claim-gates-off "
                             "was removed or expired, so the gate enforces from now on.")
                said.append(key)
    for n, val in over:
        key = f"cap:{val}"
        if key not in said:
            lines.append(f"[kill-switch-notice] WARNING: .laiath/.claim-gates-off line {n} `{val}` expires more than "
                         f"kill_switch_max_ahead_s={horizon} s ({horizon // 3600} h) ahead; the line is ignored and the gate stays enabled. "
                         f"Ask the user to rewrite it with `python .laiath/scripts/claim_funnel.py flag` (at most {horizon // 60} minutes).")
            said.append(key)
    for n, val in skipped:
        key = f"skip:{val}"
        if key not in said:
            lines.append(f"[kill-switch-notice] WARNING: .laiath/.claim-gates-off line {n} `{val}` is past the {cap}-line limit "
                         f"(only the first {cap} lines are read); the line is ignored and the gate stays enabled. "
                         "Ask the user to rewrite the file with `python .laiath/scripts/claim_funnel.py flag`.")
            said.append(key)
    return lines, said[-SAID_MAX:]


def _state_path(L, root, session):
    return os.path.join(L.ledger_dir(root), f"gate-notice.{L._safe(session)}.json")


def _read_state(IO, path):
    try:
        data = json.loads(IO.read_text(path, STATE_MAX_BYTES))
        if isinstance(data, dict):
            act = data.get("active")
            said = data.get("said")
            mode = data.get("mode")
            return ((dict(act) if isinstance(act, dict) else {}), (list(said) if isinstance(said, list) else []),
                    mode if isinstance(mode, str) else "")
    except Exception:
        pass
    return {}, [], ""


def main():
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("hook_event_name") not in EVENTS:
            return
        import time
        import _claim_ledger as L
        import _claim_schema as S
        import _safe_io as IO
        session = payload.get("session_id")
        if not L.session_ok(session):
            return
        root = L.project_root(payload.get("cwd"))
        try:
            text = IO.read_text(os.path.join(root, ".laiath", ".claim-gates-off"), L.SMALL_MAX_BYTES)
        except (OSError, ValueError):
            text = ""
        horizon = int(S.const("kill_switch_max_ahead_s"))
        cap = L.KILL_SWITCH_LINES_MAX
        active, over, skipped = scan(text, time.time(), horizon, L._slice_token_ok, cap, session)
        path = _state_path(L, root, session)
        prev_active, said, prev_mode = _read_state(IO, path)
        mode, src = L.claim_mode(root)
        lines, new_said = notices(prev_active, said, active, over, horizon, skipped, cap, announce_end=mode != "off")
        new_mode = prev_mode
        if mode != prev_mode:
            def decide(rows, fold):
                specs = [("audit_mode", None, None, {"mode": mode, "source": src}, None)]
                if mode == "off":
                    specs += L.mode_off_release_specs(fold)
                return True, specs
            res, _written = L.transact(root, session, decide)
            if res is not None:
                new_mode = mode
        if active != prev_active or new_said != said or new_mode != prev_mode:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            IO.replace_text(path, json.dumps({"active": active, "said": new_said, "mode": new_mode}, ensure_ascii=True))
        if lines:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": payload["hook_event_name"],
                                                     "additionalContext": "\n".join(lines)[:4000]}}))
    except Exception:
        return


if __name__ == "__main__":
    main()
    sys.exit(0)
