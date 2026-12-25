# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-helper selftest of the Bonsai MTP lossless driver (WP-VS1q1, C-MTPL). No server, no network."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.wl(["ALL"]),
    pytest.mark.suite(["Pre-Checkin"]),
    pytest.mark.tier("T1"),
    pytest.mark.status("active"),
    pytest.mark.needs_gpu("no"),
    pytest.mark.model(["model-agnostic"]),
]

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import test_bonsai_mtp_lossless as d  # noqa: E402


def base(**kw):
    s = {"skips": 0, "equal_fail": [], "markers": 0, "loops": 0, "expected": "batched", "route": "batched",
         "counts": (5, 0), "k1m_fallback": 0, "embed_host": 0, "head_loaded": 1, "pos0": 0.4,
         "branches": (100, 60, 20), "sites": ["verify"], "batched_failed": 0, "overlap": True,
         "concurrent_equal": 2, "stream_n": 4, "stream_eq": 4, "stream_fin": 4, "tool_n": 2, "tool_eq": 2,
         "tool_tail": 2, "tool_finish": 2, "stop_bad": [], "fb_ok": (4, 4),
         "fb_head": 1, "fb_disabled": 3, "fb_grammar": 1, "lp_drafted": 40, "lp_logprobs": "absent", "lp_warn": 1}
    s.update(kw)
    return s


def test_first_diff():
    assert d.first_diff("abc", "abc") is None
    assert d.first_diff("abcdef", "abXdef") == (2, "cdef", "Xdef")
    assert d.first_diff("abc", "abcd") == (3, "", "d")


def test_pooled_accept():
    rows = [{"m5_cycles": 10, "m5_mtp_step0_survived": 4, "m5_mtp_step1_survived": 2, "m5_mtp_drafted": 20},
            {"m5_cycles": 10, "m5_mtp_step0_survived": 6, "m5_mtp_step1_survived": 1, "m5_mtp_drafted": 20}, {}]
    pos0, pos1, drafted, cycles, s0, s1 = d.pooled_accept(rows)
    assert (pos0, pos1, drafted, cycles, s0, s1) == (0.5, 0.15, 40, 20, 10, 3)
    assert d.pooled_accept([{}])[0] == 0.0
    assert d.branches_ok(20, 10, 3) and not d.branches_ok(20, 3, 3) and not d.branches_ok(20, 10, 0)


def test_verdict_all_modes_pass_and_controls():
    for m in d.MODES:
        assert d.verdict(m, base())[0], m
    for m in d.MODES:
        assert not d.verdict(m, base(equal_fail=["x"]))[0], m  # one diff -> FAIL
        assert not d.verdict(m, base(skips=1))[0], m
        assert not d.verdict(m, base(markers=1))[0], m
        assert not d.verdict(m, base(loops=1))[0], m


def test_mode_specific_fail():
    assert not d.verdict("canary", base(pos0=0.05))[0]
    assert not d.verdict("canary", base(head_loaded=0))[0]
    assert not d.verdict("concurrent", base(overlap=False))[0]
    assert not d.verdict("concurrent", base(sites=[]))[0]
    assert not d.verdict("concurrent", base(batched_failed=1))[0]
    assert not d.verdict("stream", base(stream_eq=3))[0]
    assert not d.verdict("stream", base(stream_fin=3))[0]
    assert not d.verdict("toolcall", base(tool_tail=1))[0]
    assert not d.verdict("solo", base(branches=(100, 20, 20)))[0]
    assert not d.verdict("stop", base(stop_bad=["stop_b"]))[0]
    assert not d.verdict("fallback", base(fb_ok=(3, 4)))[0]


def test_tail_after_tool_call():
    assert d.tail_after_tool_call("<tool_call>x</tool_call>") == ""
    assert d.tail_after_tool_call("<tool_call>x</tool_call>\n") == ""
    assert d.tail_after_tool_call("<tool_call>x</tool_call> more") == "more"
    assert d.tail_after_tool_call("no tool") == ""


def test_route_and_counts_rules():
    assert not d.verdict("solo", base(route="seq"))[0]  # seq with expected batched
    assert not d.verdict("solo", base(counts=(5, 1)))[0]
    assert d.verdict("solo", base(expected="seq", route="seq", counts=(0, 4)))[0]
    assert not d.verdict("solo", base(expected="seq", route="seq", counts=(2, 4)))[0]
    assert not d.verdict("solo", base(counts=(-1, -1)))[0]
    assert d.counts_ok("batched", 5, 0) and not d.counts_ok("batched", 0, 0)


def test_k1m_and_embed_rules():
    assert not d.verdict("solo", base(k1m_fallback=1))[0]
    assert not d.verdict("solo", base(embed_host=1))[0]


def test_parse_log():
    log = "\n".join([
        "x [LAIATH] rotated verify route=batched reason=default",
        "[LAIATH] rotated verify route=batched reason=default",
        "[LAIATH] rotated verify route=seq reason=pool",
        "[LAIATH] rotated verify counts batched=1 seq=0",
        "[LAIATH] rotated verify counts batched=8 seq=0",
        "[dispatch] ptq1_0 k1m FIRING",
        "[LAIATH] mtp draft embed path=device dtype=143",
        "MTP batched spec skipped: Hadamard-rotated model site=verify",
        "\x1b[2mMTP batched spec skipped: Hadamard-rotated model site=draft\x1b[0m",
        "[LAIATH] MTP batched spec failed: oops",
        "session_cache.gdn_pertok bytes=1",
    ])
    p = d.parse_log(log)
    assert p["route"] == "batched"
    assert p["route_echo"] == [("batched", "default"), ("seq", "pool")]
    assert p["counts"] == (8, 0)  # the last counts line wins
    assert p["k1m_firing"] == 1 and p["k1m_fallback"] == 0
    assert p["embed_device"] == 1 and p["embed_host"] == 0
    assert p["sites"] == ["verify", "draft"]
    assert p["batched_failed"] == 1
    assert p["memtrace"] == "session_cache.gdn_pertok bytes=1"
    assert not p["head_skipped"]
    q = d.parse_log("MTP head skipped: no head\n[LAIATH] ptq1_0 k1m rc=3\n[LAIATH] mtp draft embed path=host dtype=143")
    assert q["head_skipped"] and q["k1m_fallback"] == 1 and q["embed_host"] == 1 and q["route"] == "none"
    assert q["counts"] == (-1, -1)


def test_fallback_verdict_r9():
    assert d.verdict("fallback", base()) == (True, "ok")
    assert d.verdict("fallback", base(fb_ok=(3, 4))) == (False, "fallback-drafted")
    assert d.verdict("fallback", base(fb_head=0)) == (False, "head-absent")
    assert d.verdict("fallback", base(fb_grammar=0))[1].startswith("fallback-events")
    assert d.verdict("fallback", base(fb_disabled=2))[1] == "fallback-events disabled=2 grammar=1"
    assert d.verdict("fallback", base(lp_drafted=0)) == (False, "lp-not-drafted")
    assert d.verdict("fallback", base(lp_drafted=None)) == (False, "lp-not-drafted")
    assert d.verdict("fallback", base(lp_logprobs="present")) == (False, "lp-logprobs-present")
    assert d.verdict("fallback", base(lp_warn=0)) == (False, "lp-warn-missing")
    assert not d.verdict("fallback", base(equal_fail=["lp"]))[0]


E = "\x1b"
_TAIL = (f' {E}[3mreal_target{E}[0m{E}[2m={E}[0m"laiath_engine::state::driver" {E}[3mevent{E}[0m{E}[2m={E}[0m'
         f'"mtp_not_used_ar_fallback" {E}[3mref_count_before{E}[0m{E}[2m={E}[0m0 {E}[3mbatch_size{E}[0m{E}[2m={E}[0m0 '
         f'{E}[3mwas_radix_replay{E}[0m{E}[2m={E}[0mfalse {E}[3mn_prefilled{E}[0m{E}[2m={E}[0m0 '
         f'{E}[3mhit{E}[0m{E}[2m={E}[0mfalse {E}[3mfields{E}[0m{E}[2m={E}[0m')


def _fb_line(ts, req_id, reason):
    # verbatim shape of runs/V06-20261210T153508Z.log:120 / :244
    return (f"[mtp] {E}[2m{ts}{E}[0m {E}[32m INFO{E}[0m {E}[2mlaiath_engine_bridge{E}[0m{E}[2m:{E}[0m "
            f"MTP loaded but request runs plain AR{_TAIL}"
            f'"event=mtp_not_used_ar_fallback req_id={req_id} reason={reason}"')


V06_DISABLED = _fb_line("2026-12-10T15:35:13.704706Z", 1, "request_disabled_mtp")
V06_GRAMMAR = _fb_line("2026-12-10T15:35:50.362024Z", 4, "needs_grammar")
# verbatim shape of runs/V06-20261210T153508Z.log:289
V06_WARN = (f"[mtp] {E}[2m2026-12-10T15:35:52.463979Z{E}[0m {E}[33m WARN{E}[0m "
            f"{E}[2mlaiath_engine_bridge{E}[0m{E}[2m:{E}[0m logprobs requested but MTP is active for this request; "
            f"logprobs disabled (no host logits source on the MTP verify path) (see #532){_TAIL}\"\"")
HEAD_LINE = "[LAIATH] MTP head loaded on Hadamard-rotated trunk (embedded)"


def test_parse_log_fallback_facts():
    p = d.parse_log(V06_GRAMMAR + "\n" + V06_DISABLED)
    assert p["fb_grammar"] == 1 and p["fb_disabled"] == 1 and p["head_present"] == 0 and p["lp_warn"] == 0
    p = d.parse_log(HEAD_LINE + "\n" + V06_WARN + "\n")
    assert p["head_present"] == 1 and p["lp_warn"] == 1 and p["fb_disabled"] == 0 and p["fb_grammar"] == 0
    assert d.specs_for("fallback")[-1]["id"] == "lp" and d.specs_for("fallback")[-1]["logprobs"]


def _fb_run(capsys, **feats):
    """Drive summarize() in fallback mode; feats overrides per-case feature dicts. -> (s, stdout)."""
    import types
    zero = {"m5_mtp_drafted": 0, "m5_cycles": 0}
    fm = {"f1": dict(zero), "f2": dict(zero), "f3": dict(zero), "fg": dict(zero),
          "lp": {"m5_mtp_drafted": 40, "m5_cycles": 20}}
    fm.update(feats)

    def r(f):
        return {"skip": None, "content": "hello", "reasoning": "", "finish": "stop", "tools": [], "feats": f,
                "tok_s": 10.0, "ntok": 5, "logprobs_present": 0}

    res = {"mtp": {k: r(v) for k, v in fm.items()},
           "ar": {k: r({}) for k in ("f1", "f2", "f3", "fg")}}
    log = "\n".join([HEAD_LINE, V06_DISABLED, V06_DISABLED, V06_DISABLED, V06_GRAMMAR, V06_WARN])
    args = types.SimpleNamespace(mode="fallback", rot_verify="batched")
    s = d.summarize(args, res, {"mtp": log, "ar": ""})
    return s, capsys.readouterr().out


def test_summarize_fallback_predicate(capsys):
    s, out = _fb_run(capsys)  # row 1: all-zero drafting, lp drafted
    assert s["fb_ok"] == (4, 4) and d.verdict("fallback", s) == (True, "ok")
    assert "MTPL fallback case=f1 drafted=0 cycles=0 ok=true" in out
    # row 2: drafted None / cycles None counts ok
    s, out = _fb_run(capsys, f2={})
    assert "MTPL fallback case=f2 drafted=none cycles=none ok=true" in out
    assert s["fb_ok"] == (4, 4)
    # row 3: cycles=1 with drafted=0 -> FAIL
    s, out = _fb_run(capsys, f3={"m5_mtp_drafted": 0, "m5_cycles": 1})
    assert "MTPL fallback case=f3 drafted=0 cycles=1 ok=false" in out
    assert s["fb_ok"] == (3, 4) and d.verdict("fallback", s) == (False, "fallback-drafted")
    # row 4: drafted=2 -> FAIL
    s, out = _fb_run(capsys, f1={"m5_mtp_drafted": 2, "m5_cycles": 1})
    assert "MTPL fallback case=f1 drafted=2 cycles=1 ok=false" in out
    assert s["fb_ok"] == (3, 4) and d.verdict("fallback", s) == (False, "fallback-drafted")


def test_leak_markers():
    assert d.leak_markers("hello") == 0
    assert d.leak_markers("a <|im_end|> b <think>") == 2
