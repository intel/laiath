# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shape test of the hook message contract (docs/standards/hook-script-programming-standard.md section 8, SID-009) for the claim-audit hook family:
claim-dispatch-gate, claim-step-gate, claim-pass-gate, claim-integrity-guard, claim-main-stop, claim-author-hold, claim-author-register-gate.
One test per converted hook: line 1 `<hook>: denied|blocked (<reason id>) - <what failed>`, line 2 `NEXT:`, byte limits (first message 1300 bytes,
no line over 400 bytes, system line 200 bytes). Payload lines a model must copy (the decision-format block of the main stop, the exact dispatch
prompts of the pass gate) are the one thing counted outside the first-message limit. The hooks claim-verdict-recorder, claim-write-observer,
claim-handback-ledger and claim-seal-key-provision emit no denial or block text (`test_no_text_hooks_emit_no_denial`)."""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "claim_audit"))

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_schema as S  # noqa: E402

FIRST_MAX, LINE_MAX, SYSTEM_MAX = 1300, 400, 200
FIXTURES = os.path.join(HERE, "fixtures", "claim_audit")
FENCE = "```"


def split_payload(text: str):
    """`(head, payload)`: the head is the verdict, NEXT, STOP and DETAIL lines; the payload is everything after them (the text a model copies)."""
    lines = text.split("\n")
    n = 0
    while n < len(lines) and (n == 0 or lines[n].startswith(("NEXT: ", "STOP: ", "DETAIL: "))):
        n += 1
    return lines[:n], lines[n:]


def fitted(head, hook: str) -> str:
    """The head as the hook shell prints it: DETAIL lines go to the detail file when the head is over the limits (R12)."""
    saved = os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
    try:
        return S.fit_message("\n".join(head), hook, "shape", root=tempfile.mkdtemp())
    finally:
        if saved is not None:
            os.environ["LAIATH_HOOK_DETAIL_INLINE"] = saved


def check_shape(text: str, hook: str, verdict: str, system: str | None = None) -> None:
    """The contract: line 1 verdict, line 2 NEXT, STOP where a retry can loop, byte limits on the head after the detail-file move."""
    head, _payload = split_payload(text)
    assert re.match(r"^%s: %s \([a-z0-9_+\-]+\) \u2014 \S" % (re.escape(hook), verdict), head[0]), head[0]
    assert head[1].startswith("NEXT: "), head[:2]
    assert any(ln.startswith("STOP: ") for ln in head[2:]), "no STOP line"
    out = fitted(head, hook)
    assert len(out.encode("utf-8")) <= FIRST_MAX, len(out.encode("utf-8"))
    assert all(len(ln.encode("utf-8")) <= LINE_MAX for ln in out.split("\n")), [len(ln.encode("utf-8")) for ln in out.split("\n")]
    if system is not None:
        assert len(system.encode("utf-8")) <= SYSTEM_MAX, len(system.encode("utf-8"))
        assert system.startswith("%s: %s (" % (hook, verdict)), system


def fixture_results(hook: str):
    """The expected text and system of every replay entry whose text belongs to `hook`."""
    out = []
    for f in sorted(glob.glob(os.path.join(FIXTURES, "*", "*.json"))):
        with open(f, encoding="utf-8") as fh:
            exp = (json.load(fh) or {}).get("expect") or {}
        text = exp.get("text") or exp.get("reason")
        if isinstance(text, str) and text.startswith(hook + ": "):
            out.append((os.path.basename(f), text, exp.get("system")))
    return out


def check_corpus(hook: str, verdict: str, minimum: int) -> None:
    items = fixture_results(hook)
    assert len(items) >= minimum, (hook, len(items))
    for name, text, system in items:
        try:
            check_shape(text, hook, verdict, system if isinstance(system, str) and system else None)
        except AssertionError as e:
            raise AssertionError("%s: %s" % (name, e))


def test_claim_dispatch_gate():
    import test_claim_gate_decision as TG
    r_allow, _specs = TG.decide(TG.agent([TG.entry()]))
    assert (r_allow["decision"], r_allow["kind"], r_allow["text"]) == ("allow", "registered", "")
    assert r_allow["updated_input"] is not None
    r, _ = TG.decide(TG.skill([TG.entry()]))
    check_shape(r["text"], "claim-dispatch-gate", "denied", r.get("system"))
    r2, _ = TG.decide(TG.skill([TG.entry(evidence=[TG.TestEvidencePathRule.OUTSIDE])]))
    check_shape(r2["text"], "claim-dispatch-gate", "denied", r2.get("system"))
    assert r["text"] != r2["text"]


def test_claim_step_gate():
    import test_claim_step_gate as TS
    res, _ = TS.step(TS.blocked(claim_kind="root_cause"))
    check_shape(res["text"], "claim-step-gate", "denied", res.get("system"))
    check_corpus("claim-step-gate", "denied", 5)


def test_claim_pass_gate():
    check_corpus("claim-pass-gate", "denied", 5)


def test_claim_integrity_guard():
    check_corpus("claim-integrity-guard", "denied", 20)


def test_claim_main_stop():
    check_corpus("claim-main-stop", "blocked", 10)
    # the decision-format block rides in the detail file, not in the first message: NEXT names it, no payload line follows the head
    asked = [(n, t) for n, t, _s in fixture_results("claim-main-stop") if "```claim-decisions" in t]
    assert len(asked) >= 5, len(asked)
    for name, text in asked:
        head, payload = split_payload(text)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py build puts refused ids and the undecided ids inline as payload;
        # failure was "('stop-decision-med-no-containment.json', ['c1 refused (med_no_containment): ...'"; verdict: TEST-WRONG;
        # evidence: the hook message contract (refused id + reason inline); action: test edited, payload limited to those two line forms and fitted with the payload.
        assert all(ln.startswith("still undecided:") or " refused (" in ln or ln.startswith("(+") for ln in payload), (name, payload[:2])
        assert "DETAIL line below" in head[1] or "the decision stands" in head[1], (name, head[1])
        out = fitted(head + payload, "claim-main-stop")
        assert "```claim-decisions" not in out, name
        assert re.search(r"^DETAIL: see \S+\.md$", out, re.M), name
        assert len(out.encode("utf-8")) <= FIRST_MAX, (name, len(out.encode("utf-8")))


def test_claim_author_hold():
    kinds = list(S.schema()["author_block_text"])
    assert len(kinds) >= 10
    for kind in kinds:
        text = A.block_text(kind)
        check_shape(text, "claim-author-hold", "blocked")
        assert "(%s)" % kind in text.split("\n")[0]
        assert len(text.encode("utf-8")) <= FIRST_MAX, (kind, len(text.encode("utf-8")))
    check_corpus("claim-author-hold", "blocked", 5)


def test_claim_author_register_gate():
    m = load_hook("claim-author-register-gate.py")
    texts = {"claims-unregistered": m.REASON, "claims-empty": m.REASON_EMPTY, "claims-none": m.REASON_NONE,
             "dispatch-unintercepted": m.REASON_UNINTERCEPTED,
             "dispatch-unintercepted-problem": m._unintercepted_problems(["entry 1: missing evidence"])}
    for name, text in texts.items():
        check_shape(text, "claim-author-register-gate", "blocked")
        assert len(text.encode("utf-8")) <= FIRST_MAX, (name, len(text.encode("utf-8")))
    assert len(set(texts.values())) == len(texts)
    assert "Problem: entry 1: missing evidence" in texts["dispatch-unintercepted-problem"]


def test_no_text_hooks_emit_no_denial():
    for name in ("claim-verdict-recorder.py", "claim-write-observer.py", "claim-handback-ledger.py", "claim-seal-key-provision.py"):
        with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as fh:
            src = fh.read()
        assert '"decision": "block"' not in src and '"deny"' not in src and "permissionDecision" not in src, name
