#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SessionStart hook: provision the claim-audit seal key of one conversation session (plan P4, UD-8, advisory, stdlib only).

The key is per session: `<folder of integrity.key_path>/sessions/<safe session id>.key` (`_claim_ledger.key_path(session=...)`; by default
`<project root>/.laiath/.claim-audit/sessions/<safe session id>.key`, created only under a project root that already holds a `.laiath` folder and
never under HOME), 32 random bytes from `os.urandom`, file mode 0600, directories 0700, linked in atomically by `_claim_ledger.load_key(create=True)`. Parallel sessions
never share a key and a new session never overwrites another's. The per-run file named by the env `CLAIM_AUDIT_SEAL_KEY_FILE` (CI and
headless runs: a file under the run directory; the same code path) wins over the per-session path.

The payload field `source` decides: `startup` and `clear` (a new conversation) create the key when it is missing; `resume` and `compact`
(the same conversation goes on) reuse the existing key and NEVER create one, so a resumed session whose key is gone is reported, not silently
re-keyed (its sealed rows then fail as `seal_key_unavailable`). A payload without a usable `session_id` and no per-run file gives no key.
An existing key is never rewritten (a short, long or non-regular file is left alone too). This hook is the only writer of a key: the ledger
writers load it with `create=False` and the integrity guard denies every agent write to it. The seal flag `integrity.seal` of the schema is
not touched here.

Dependence on probe P8 (the session id stays the same across `resume` and `fork`): the key file is named by the payload `session_id`, so a
resumed or forked conversation finds its key only while P8 holds. When P8 is false the conversation arrives with a new session id, no key
is minted for it (`resume`, `compact` and `fork` never create one; only `startup` and `clear` do), its writers run unsealed and record one
`hook_gap(seal_key_missing)`; nothing blocks and no row of the old key is re-sealed.

Never blocks and prints nothing on stdout: a key that cannot be created or found gives a fault record only and exit 0 (the writers then write
unsealed rows and record `hook_gap(seal_key_missing)`). Exception: a missing key on `resume` or `compact`, and a payload without a usable `session_id`, while the claim-audit
mode is `off` (`_claim_ledger.claim_audit_off`) record no fault, because no seal can matter then.
"""
import json
import os
import sys

CREATE_SOURCES = ("startup", "clear")      # a new conversation: the key is minted; every other source reuses


def _payload():
    try:
        raw = sys.stdin.read()
        p = json.loads(raw) if raw.strip() else {}
    except Exception:
        return {}
    return p if isinstance(p, dict) else {}


def _fault(exc, payload):
    """Fault log only (SID-009 M1): no stderr output; a failing recorder is ignored."""
    try:
        from _hook_errors import hook_error
        hook_error("claim-seal-key-provision", exc, payload if isinstance(payload, dict) else None, "open")
    except Exception:
        pass


def _mode_off(payload):
    """True when the claim-audit mode is `off` for the project of this payload; an exception means "not off" (the fault stays)."""
    try:
        return bool(L.claim_audit_off(L.project_root(payload.get("cwd"))))
    except Exception:
        return False


try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _claim_ledger as L
    payload = _payload()
    sid = payload.get("session_id")
    create = payload.get("source") in CREATE_SOURCES
    if L.session_ok(sid):
        root = L.project_root(payload.get("cwd"))
        path = L.key_path(session=sid, root=root)
        if not path:
            _fault(ValueError("no seal key folder: %s holds no .laiath folder (nothing is created; the seal stays unverifiable)" % root), payload)
    elif os.environ.get(L.KEY_FILE_ENV):
        path = L.key_path()
    else:
        path = None
        # no session_id: the fault is recorded only while the claim-audit mode is not off, like the missing key below
        if not _mode_off(payload):
            _fault(ValueError("the payload has no usable session_id: no seal key is provisioned"), payload)
    # HOOK-CHANGE-TRIAGE hook-message-contract: fault row only when the seal can matter; failure was "91 RuntimeError rows on compact with mode off"; verdict: HOOK-WRONG; evidence: a compact with the mode off wrote a fault row for each missing key.
    if path and L.load_key(path, create=create) is None and (create or not _mode_off(payload)):
        _fault(RuntimeError("no usable seal key at %s (%s); the seal stays unverifiable"
                            % (path, "missing, unreadable, short or not writable" if create else "source %r never creates one" % payload.get("source"))), payload)
except Exception as e:  # advisory: never blocks
    _fault(e, None)
sys.exit(0)
