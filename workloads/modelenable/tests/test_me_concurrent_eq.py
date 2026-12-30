#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests of me_concurrent_eq (WP-V): log parsing, the verdict terms and the me_client C-BGLOAD argv drop, on synthetic
logs. Each verdict term is paired with a mutated input under which it must fail (positive control)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
REPO = ME.parents[1]
sys.path.insert(0, str(ME))
import me_client  # noqa: E402
import me_concurrent_eq as ce  # noqa: E402

SCRATCH = REPO / ".laiath" / "tmp" / "run"


def _tmp():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=SCRATCH)


def _slots(mc=4, ctx=8192, draft=True, **over):
    kvb = mc * -(-ctx // 64) + 8
    swa = mc
    conv = 16 + mc + (mc if draft else 0)
    kv = kvb * 2097152 + swa * 251658240 + (kvb * 786432 if draft else 0)
    f = dict(kv_blocks=kvb, swa_slots=swa, conv_slots=conv, bytes=kv + conv * 3833856, ceiling=9, fit=1)
    f.update(over)
    slots = f"INKLING2-SLOTS mc={mc} " + " ".join(f"{k}={v}" for k, v in f.items())
    alloc = f"INKLING2-ALLOC dense=1 resident=2 kv={kv} conv={conv * 3833856} scratch=3 margin=4 total=5 limit=1000 fits=1 host_anon=0"
    return [slots, alloc]


# ---------------------------------------------------------------- slots / alloc / device

def test_slots_formula_and_mutations():
    p = ce.parse_log(_slots())
    assert ce.slots_formula(p, 4, 8192, True) and ce.slots_fit(p) and ce.alloc_fits(p)
    assert not ce.slots_formula(p, 4, 8192, False)  # draft flag mismatch
    assert not ce.slots_formula(p, 3, 8192, True)  # mc mismatch
    for over in ({"kv_blocks": 519}, {"swa_slots": 5}, {"conv_slots": 25}, {"bytes": 1}):
        assert not ce.slots_formula(ce.parse_log(_slots(**over)), 4, 8192, True), over
    # the kv term of the SLOTS line must equal the ALLOC kv= field
    lines = _slots()
    lines[1] = lines[1].replace(" kv=", " kv=1")
    assert not ce.slots_formula(ce.parse_log(lines), 4, 8192, True)
    assert not ce.slots_fit(ce.parse_log(_slots(fit=0)))
    assert not ce.slots_formula(ce.parse_log([]), 4, 8192, True)


def test_device_peak_uses_alloc_limit_not_ttm_limit():
    base = _slots() + ["INKLING2-DEVICE tracked=10 peak=900 limit=5000"]
    ok, suffix = ce.device_peak(ce.parse_log(base))
    assert ok and "lines=1 alloc_limit=1000 max_peak=900" in suffix
    # a peak between the ALLOC limit (1000) and the DEVICE TTM limit (5000) is a failure
    mid = _slots() + ["INKLING2-DEVICE tracked=10 peak=900 limit=5000", "INKLING2-DEVICE tracked=10 peak=1500 limit=5000"]
    assert not ce.device_peak(ce.parse_log(mid))[0]
    assert not ce.device_peak(ce.parse_log(_slots()))[0]  # no DEVICE line
    nolimit = [_slots()[0], "INKLING2-ALLOC dense=1 limit=unknown fits=1", "INKLING2-DEVICE tracked=1 peak=2 limit=3"]
    assert not ce.device_peak(ce.parse_log(nolimit))[0]


# ---------------------------------------------------------------- max_batch / spec

def test_max_batch_ar_only_log():
    p = ce.parse_log(["INKLING2-BATCH step n=1", "\x1b[2m2026\x1b[0m INKLING2-BATCH step n=3", "INKLING2-BATCH step n=2"])
    assert ce.max_batch(p) == (3, 0, 3)
    assert ce.max_batch(ce.parse_log(["INKLING2-BATCH step n=1"]))[2] < ce.MIN_BATCH


def test_max_batch_takes_spec_host_lines():
    p = ce.parse_log(["INKLING2-BATCH step n=1", "INKLING2-SPEC-BATCH n=4 accepted=7,3,0,1"])
    assert ce.max_batch(p) == (1, 4, 4)


def test_spec_mix_and_stop_window_and_hist():
    log = ["INKLING2-SPEC-STOP pos=1 run_len=5 after_reject=0 id=2",       # before the window
           "INKLING2-SPEC-BATCH n=2 accepted=7,3",                        # mixed
           "INKLING2-SPEC-STOP pos=2 run_len=5 after_reject=0 id=2",      # inside the run, in the window
           "INKLING2-SPEC-STOP pos=4 run_len=5 after_reject=0 id=2",      # last position: not inside
           "INKLING2-SPEC-STOP pos=0 run_len=5 after_reject=1 id=2",      # after a reject
           "INKLING2-SPEC-BATCH n=2 accepted=7,7",                        # not mixed
           "INKLING2-SPEC-BATCH n=1 accepted=0",
           "INKLING2-SPEC-STOP pos=0 run_len=5 after_reject=0 id=2"]      # after the last n>=2 line
    p = ce.parse_log(log)
    assert ce.mixed_accept_rounds(p) == 1 and ce.stop_in_run(p) == 1
    assert ce.accept_hist(p) == [1, 0, 0, 1, 0, 0, 0, 3]
    assert ce.mixed_accept_rounds(ce.parse_log(["INKLING2-SPEC-BATCH n=2 accepted=7,7"])) == 0  # control: no partial accept


# ---------------------------------------------------------------- cascade / chunk / slot reuse

def test_cascade_blocks_window():
    ok, s = ce.cascade_blocks(ce.parse_log(["INKLING2-CASCADE prefix_blocks=32 n=4"]), [2048, 2048, 2100, 2048])
    assert ok and "lines=1 expect_min=32 expect_max=32 seen_min=32 seen_max=32" in s
    assert not ce.cascade_blocks(ce.parse_log(["INKLING2-CASCADE prefix_blocks=33 n=4"]), [2048, 2048])[0]  # outside the range
    assert not ce.cascade_blocks(ce.parse_log(["INKLING2-CASCADE prefix_blocks=31 n=4"]), [2048, 2048])[0]
    assert not ce.cascade_blocks(ce.parse_log(["INKLING2-CASCADE prefix_blocks=32 n=1"]), [2048])[0]  # n < 2: no line
    assert not ce.cascade_blocks(ce.parse_log(["INKLING2-CASCADE prefix_blocks=0 n=2"]), [10, 20])[0]  # expect_min < 1


def test_chunk_sessions_and_slot_reuse():
    log = ["INKLING2-CHUNK sess=7 start=0 len=2048 interleaved=1", "INKLING2-CHUNK sess=7 start=2048 len=2048 interleaved=1",
           "INKLING2-CHUNK sess=9 start=0 len=2048 interleaved=0", "INKLING2-CHUNK sess=9 start=2048 len=2048 interleaved=1",
           "INKLING2-CHUNK sess=9 start=4096 len=1000 interleaved=1", "INKLING2-CHUNK sess=3 start=0 len=10 interleaved=0"]
    assert ce.chunk_sessions(ce.parse_log(log)) == (2, 2)
    assert ce.chunk_sessions(ce.parse_log(log[:2]))[0] == 1
    jl = ["INKLING2-BATCH join id=1 slot=0 n=1", "INKLING2-BATCH leave id=1 slot=2 n=3",  # before the cancel mark
          "INKLING2-BATCH leave id=4 slot=1 n=3",                                      # the cancelled session (index 2 onward)
          "INKLING2-BATCH join id=5 slot=1 n=4"]
    assert ce.slot_reuse(ce.parse_log(jl), 2)[0]
    assert not ce.slot_reuse(ce.parse_log(jl[:3]), 2)[0]  # no later join
    assert not ce.slot_reuse(ce.parse_log(jl[:3] + ["INKLING2-BATCH join id=5 slot=3 n=4"]), 2)[0]  # joiner took another slot


def test_mode_chunk_counts_the_concurrent_window_only():
    """T08: CHUNK-SESSIONS counts the sessions that chunk while the concurrent requests run, not the sizing, solo or
    rerun sessions logged by the same server (the 20261218 run counted 9)."""
    log = []

    def chunk(sess, n):
        return [f"[laiath] INKLING2-CHUNK sess={sess} start={2048 * k} len=2048 interleaved=1" for k in range(n)]

    class Srv:
        base = "http://fake"

        def snapshot(self):
            return list(log)

    class Run:
        def start(self, name, **kw):
            return Srv()

        def log(self, srv):
            return srv.snapshot()

    window = chunk(11, 2) + chunk(12, 3) + chunk(13, 1)

    def conc(base, specs, **kw):
        log.extend(window)
        return [{"text": "t", "reasoning": "", "tools": None, "finish": "stop"} for _ in specs]

    def solo(base, specs, **kw):
        log.extend(chunk(1, 2) + chunk(2, 2))
        return []

    def rerun(base, spec):
        log.extend(chunk(20, 3))
        return {"text": "t", "reasoning": "", "tools": None, "finish": "stop"}

    names = ("sized_text", "run_solo", "run_concurrent", "run_request", "print_reqs", "pair_verdicts", "tally")
    saved = {n: getattr(ce, n) for n in names}
    ce.sized_text = lambda base, mk, lo, hi, tag: ("doc " + tag, 6000)
    ce.run_solo, ce.run_concurrent, ce.run_request = solo, conc, rerun
    ce.print_reqs, ce.pair_verdicts, ce.tally = (lambda *a: None), (lambda *a, **k: []), (lambda v: {})
    try:
        _, _, checks, _, _ = ce.mode_chunk(type("A", (), {"tag": "T08"})(), Run())
        assert checks["chunk_sessions"]
        assert ce.chunk_sessions(ce.parse_log(log)) == (5, 2)  # control: the whole log counts every phase
        log.clear()
        window[:] = chunk(11, 2) + chunk(12, 1)
        _, _, checks, _, _ = ce.mode_chunk(type("A", (), {"tag": "T08"})(), Run())
        assert not checks["chunk_sessions"]  # one concurrent session chunked: solo/rerun sessions must not make up the count
    finally:
        for n, f in saved.items():
            setattr(ce, n, f)


def test_joinleave_reads_plan_field_order():
    """FIX1: the engine prints `join|leave id=<id> slot=<ring line> n=<N>` (plan.md:125); `slot` is the ring line."""
    jl = ["[laiath] INKLING2-BATCH leave id=4 slot=2 n=3", "[laiath] INKLING2-BATCH join id=5 slot=2 n=4"]
    p = ce.parse_log(jl)
    assert p["leaves"][0][1] == {"id": 4, "slot": 2, "n": 3}
    assert p["joins"][0][1] == {"id": 5, "slot": 2, "n": 4}
    ok, leave_slot, join_slot = ce.slot_reuse(p, 0)
    assert ok and leave_slot == 2 and join_slot == 2


# T09 run 20261218T054144Z server.log lines 348-552 (batch lines only, in order)
_T09_BATCH = ["[laiath] INKLING2-BATCH join id=6 slot=3 n=2", "[laiath] INKLING2-BATCH join id=7 slot=2 n=2",
              "[laiath] INKLING2-BATCH join id=9 slot=0 n=4", "[laiath] INKLING2-BATCH join id=8 slot=1 n=4",
              "[laiath] INKLING2-BATCH leave id=7 slot=2 n=3", "[laiath] INKLING2-BATCH join id=10 slot=2 n=4",
              "[laiath] INKLING2-BATCH leave id=6 slot=3 n=3", "[laiath] INKLING2-BATCH join id=11 slot=3 n=4",
              "[laiath] INKLING2-BATCH leave id=9 slot=0 n=3", "[laiath] INKLING2-BATCH leave id=10 slot=2 n=2",
              "[laiath] INKLING2-BATCH leave id=8 slot=1 n=0", "[laiath] INKLING2-BATCH leave id=11 slot=3 n=0"]


def test_t09_real_log_cancel_mark_decides_slot_reuse():
    """T09 FAIL: the 20-delta cancel landed after every leave (mark past the end), so no leave follows it;
    a cancel while the batch is full (mark before the first leave) finds the freed slot rejoined."""
    p = ce.parse_log(_T09_BATCH)
    assert ce.slot_reuse(p, len(_T09_BATCH)) == (False, None, None)
    assert ce.slot_reuse(p, 4) == (True, 2, 2)


def test_body_thinking_only_when_spec_asks():
    msgs = [{"role": "user", "content": "x"}]
    assert ce._body({"messages": msgs})["chat_template_kwargs"] == {"enable_thinking": False}
    assert ce._body({"messages": msgs, "thinking": True})["chat_template_kwargs"] == {"enable_thinking": True}


def test_joinleave_cancelled_request_streams_reasoning():
    """Only the cancelled request turns thinking on (its thought deltas reach the client from token one);
    the five compared requests keep thinking off."""
    seen = {}

    def conc(base, specs, **kw):
        seen["specs"] = specs
        raise _Stop()

    class Srv:
        base = "http://fake"

        def snapshot(self):
            return []

    class Run:
        def start(self, name, **kw):
            return Srv()

    saved = (ce.run_concurrent, ce.run_solo)
    ce.run_concurrent, ce.run_solo = conc, (lambda base, specs: [])
    try:
        try:
            ce.mode_joinleave(type("A", (), {"tag": "T09"})(), Run())
        except _Stop:
            pass
    finally:
        ce.run_concurrent, ce.run_solo = saved
    th = [bool(s.get("thinking")) for s in seen["specs"]]
    assert th == [False, False, True, False, False, False]
    assert seen["specs"][2]["cancel_after"] == 20


class _Stop(Exception):
    pass


class _FakeSrv:
    def __init__(self, live, name):
        self.live, self.name, self.base = live, name, "http://fake/" + name
        live.add(name)

    def stop(self):
        self.live.discard(self.name)
        return 0


class _FakeRun:
    """Records the servers alive at each start: a second resident model server is the T05 load refusal."""

    def __init__(self):
        self.live, self.max_live = set(), 0

    def start(self, name, **kw):
        s = _FakeSrv(self.live, name)
        self.max_live = max(self.max_live, len(self.live))
        return s


def _one_server_at_a_time(mode, monkeypatch_attrs):
    run = _FakeRun()
    saved = {k: getattr(ce, k) for k in monkeypatch_attrs}
    try:
        for k, v in monkeypatch_attrs.items():
            setattr(ce, k, v)

        class A:
            draft = "d.gguf"
        try:
            mode(A(), run)
        except _Stop:
            pass
    finally:
        for k, v in saved.items():
            setattr(ce, k, v)
    return run.max_live


def _conc_stop(base, specs, **kw):
    raise _Stop()


def test_spec_mode_runs_one_model_server_at_a_time():
    """T05: the ref (--no-dspark) and the draft server are never resident together (INKLING2-OFFLOAD-REFUSED otherwise)."""
    attrs = {"run_solo": lambda base, specs, **kw: [{} for _ in specs], "run_concurrent": _conc_stop}
    assert _one_server_at_a_time(ce.mode_spec, attrs) == 1


def test_radix_mode_runs_one_model_server_at_a_time():
    """T06: the cold ref and the draft server are never resident together; the draft server is seeded once."""
    seeds = []
    attrs = {"run_solo": lambda base, specs, **kw: [{} for _ in specs], "run_concurrent": _conc_stop,
             "sized_text": lambda base, wrap, lo, hi, nonce: ("doc", 6400),
             "served_tokens": lambda base, messages: seeds.append(base) or 6400}
    assert _one_server_at_a_time(ce.mode_radix, attrs) == 1
    assert seeds == ["http://fake/server"]


def test_radix_mode_solo_twin_runs_the_spec_route():
    """T06: the cold solo twin loads the draft like the concurrent server (spec vs spec; an AR twin differs at near ties, S3 RA-9)."""
    kws = {}

    class Run(_FakeRun):
        def start(self, name, **kw):
            kws[name] = kw
            return super().start(name, **kw)

    attrs = {"run_solo": lambda base, specs, **kw: [{} for _ in specs], "run_concurrent": _conc_stop,
             "sized_text": lambda base, wrap, lo, hi, nonce: ("doc", 6400),
             "served_tokens": lambda base, messages: 6400}
    saved = {k: getattr(ce, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(ce, k, v)

        class A:
            draft = "d.gguf"
        try:
            ce.mode_radix(A(), Run())
        except _Stop:
            pass
    finally:
        for k, v in saved.items():
            setattr(ce, k, v)
    assert kws["ref-cold"].get("draft") is True and not kws["ref-cold"].get("no_dspark")
    assert kws["server"].get("draft") is True


# ---------------------------------------------------------------- verdict

def _t(rows=4, equal=4, ties=0, diff=0):
    return {"rows": rows, "equal": equal, "ties": ties, "diff": diff, "max_margin": 0.0}


def test_passes_only_at_diff0_ties0_batch2():
    assert ce.passes("rows", _t(), 2, {})[0]
    assert not ce.passes("rows", _t(equal=3, diff=1), 2, {})[0]
    assert not ce.passes("rows", _t(equal=3, ties=1), 2, {})[0]  # a tie outside chunk mode
    assert not ce.passes("rows", _t(), 1, {})[0]
    assert ce.passes("chunk", _t(equal=3, ties=1), 2, {})[0]  # chunk allows one
    assert not ce.passes("chunk", _t(equal=2, ties=2), 2, {})[0]
    assert not ce.passes("chunk", _t(equal=3, ties=0, diff=1), 2, {})[0]
    assert not ce.passes("canary", _t(), 2, {"slots_fit": False})[0]  # canary needs fit=1
    assert ce.passes("canary", _t(), 2, {"slots_fit": True})[0]


def test_classify_equal_tie_diff():
    a = {"text": "x", "reasoning": "", "tools": [], "finish": "stop", "lp": []}
    assert ce.classify(a, dict(a))[0] == "equal"
    assert ce.classify(a, dict(a, text="y"))[0] == "diff"
    assert ce.classify(a, dict(a, text="y"), lambda s, c: {"margin": 0.1})[0] == "tie"
    assert ce.classify(a, dict(a, text="y"), lambda s, c: None)[0] == "diff"
    assert ce.classify(a, dict(a, lp=[1]), cmp_lp=True)[0] == "diff"
    assert ce.tally([("equal", 0.0), ("tie", 0.2), ("diff", 0.0)]) == {"rows": 3, "equal": 1, "ties": 1, "diff": 1, "max_margin": 0.2}


def test_conc_line_matches_testset_shape():
    import re
    p = ce.parse_log(["INKLING2-BATCH step n=3", "INKLING2-BATCH solo reason=sampled"])
    line = ce.conc_line("rows", 4, _t(), p)
    assert re.match(r"^ME_CONC mode=rows n=4 rows=(\d+) equal=\1 ties=0 diff=0 max_margin=\S+ max_batch=([2-9]|\d{2,})", line)
    assert line.endswith("solo=1")


def test_usage_cached_forms():
    assert ce._usage_cached({"cached_tokens": 5}) == 5
    assert ce._usage_cached({"prompt_tokens_details": {"cached_tokens": 7}}) == 7
    assert ce._usage_cached({"prompt_tokens": 100, "actual_prefill_tokens": 36}) == 64
    assert ce._usage_cached({"prompt_tokens": 100}) == 0


def test_usage_cached_reads_laiath_metrics():
    # laiath-api shape (openai/schema.rs:721): usage has only the 3 counts, actual_prefill_tokens is in laiath_metrics
    resp = {"usage": {"prompt_tokens": 6466, "completion_tokens": 1024, "total_tokens": 7490},
            "laiath_metrics": {"actual_prefill_tokens": 16}}
    assert ce._usage_cached(resp["usage"], resp["laiath_metrics"]) == 6450
    assert ce._usage_cached(resp["usage"], None) == 0
    assert ce._usage_cached(None, {"actual_prefill_tokens": 16}) == 0


def test_dump_rows_first_divergence(tmp_path):
    solo = [{"text": "abcdef", "reasoning": "", "finish": "length"}, {"text": "same", "reasoning": "", "finish": "stop"}]
    conc = [{"text": "abcXef", "reasoning": "", "finish": "length", "cached": 834}, dict(solo[1])]
    p = tmp_path / "radix-rows.json"
    ce.dump_rows(p, solo, conc)
    import json
    rows = json.loads(p.read_text(encoding="utf-8"))
    assert [r["div_text"] for r in rows] == [3, None]
    assert ce.first_div("ab", "abc") == 2


# ---------------------------------------------------------------- me_client C-BGLOAD argv drop

def test_bg_load_drops_earlier_max_concurrent_pair():
    old = os.environ.get("LAIATH_ME_EXTRA_ARGV")
    try:
        os.environ["LAIATH_ME_EXTRA_ARGV"] = "--max-concurrent 4 --tag t"
        with _tmp() as d:
            s = me_client.Server("x.exe", "g.gguf", ["--device", "0", "--max-concurrent", "1", "--max-ctx", "64"], {}, d)
        assert s.argv.count("--max-concurrent") == 1 and s.argv[-4:] == ["--max-concurrent", "4", "--tag", "t"]
        assert "1" not in s.argv[4:-4] and "--max-ctx" in s.argv
        os.environ["LAIATH_ME_EXTRA_ARGV"] = "--tag t"  # control: no carried pair, the driver's pair stays
        with _tmp() as d:
            s = me_client.Server("x.exe", "g.gguf", ["--max-concurrent=2"], {}, d)
        assert "--max-concurrent=2" in s.argv
    finally:
        if old is None:
            os.environ.pop("LAIATH_ME_EXTRA_ARGV", None)
        else:
            os.environ["LAIATH_ME_EXTRA_ARGV"] = old
    assert me_client.drop_flag_pair(["a", "--f=1", "b", "--f", "2", "c"], "--f") == ["a", "b", "c"]


def test_tee_prefixes_cover_s4_lines():
    for p in ("INKLING2-SLOTS ", "INKLING2-ALLOC ", "INKLING2-DEVICE "):
        assert p in me_client.TEE_PREFIXES


def test_tee_prefixes_cover_mg_spec_route_and_done():
    # the shared drivers (me_2a_smoke, me_2c_e2e) print no engine line themselves: the route and done lines reach the
    # case log only through the live tee
    assert "MG-SPEC-ROUTE req=r1 route=spec reason=ok active=0".startswith(me_client.TEE_PREFIXES)
    assert "MG-SPEC-DONE req=r1 rounds=3 mean_accept_len=2.000 tokens=6 finish=stop declined=0".startswith(
        me_client.TEE_PREFIXES)
    assert not "MG-SPEC round=1 vw=3 accept=2 pos=10 start=10 ctx_end=10".startswith(me_client.TEE_PREFIXES)


def test_tee_prefixes_cover_mg_spec_adapt():
    assert "MG-SPEC-ADAPT m_hist=1,2,0,3,0,0,0 explore=1 cur=3 ms=-,-,-,-,-,-,-".startswith(me_client.TEE_PREFIXES)
    assert not "MG-SPEC-INIT block=16 verify_width=3".startswith(me_client.TEE_PREFIXES)


# ---------------------------------------------------------------- rows-long (C-ROWSLONG, WP-V2)

def _rows_long(prompt=1150, completion=256, cached=0, top=4, bad=None):
    """Run mode_rows_long on fakes; returns (tally, flags, evidence, calls)."""
    calls = {"sized": [], "solo": [], "conc": []}

    class Srv:
        base = "http://fake"

    class Run:
        def start(self, name, **kw):
            return Srv()

        def log(self, srv):
            return [f"INKLING2-BATCH step n={top}"]

    def rec(i, **over):
        r = {"text": f"t{i}", "reasoning": "", "tools": [], "finish": "length", "lp": [], "prompt_tokens": prompt,
             "completion_tokens": completion, "cached": cached, "cancelled": False}
        r.update(over)
        return r

    def sized(base, wrap, lo, hi, nonce):
        calls["sized"].append((lo, hi, nonce))
        return "doc " + nonce, prompt

    def solo(base, specs, **kw):
        calls["solo"].append((specs, kw))
        return [rec(i, **(bad or {}).get("solo", {}).get(i, {})) for i in range(len(specs))]

    def conc(base, specs, **kw):
        calls["conc"].append(specs)
        return [rec(i, **(bad or {}).get("conc", {}).get(i, {})) for i in range(len(specs))]

    names = ("sized_text", "run_solo", "run_concurrent", "print_reqs")
    saved = {n: getattr(ce, n) for n in names}
    ce.sized_text, ce.run_solo, ce.run_concurrent, ce.print_reqs = sized, solo, conc, (lambda *a: None)
    try:
        a = type("A", (), {"tag": "V26b", "max_concurrent": "4"})()
        t, p, flags, ev, _ = ce.mode_rows_long(a, Run())
    finally:
        for n, f in saved.items():
            setattr(ce, n, f)
    return t, flags, ev, calls


def test_mode_rows_long_specs_flags_and_evidence():
    t, flags, ev, calls = _rows_long()
    assert [c[2] for c in calls["sized"]] == [f"rowslong-s4p-{k}" for k in range(4)]
    assert all((lo, hi) == (1100, 1200) for lo, hi, _ in calls["sized"])
    solo_specs, solo_kw = calls["solo"][0]
    conc_specs = calls["conc"][0]
    assert solo_kw == {"lp": True, "extras": ce.DISABLE_RADIX}
    assert len(solo_specs) == len(conc_specs) == 4
    assert all(s["max_tokens"] == 256 and not s.get("thinking") for s in solo_specs + conc_specs)
    assert all(s["extras"] == ce.DISABLE_RADIX for s in conc_specs)
    assert [bool(s.get("stream")) for s in conc_specs] == [False, True, False, True]
    assert len({s["messages"][0]["content"] for s in solo_specs}) == 4
    assert flags == {"long_rows": True, "cold": True, "batch4": True}
    assert ev == ["V26b ROWS-LONG ok=1 prompt_min=1150 completion_min=256 kv_max=1406 cold=1 cached_max=0"]
    assert ce.passes("rows-long", t, 4, flags)[0]
    # positive controls: each flag false makes the verdict fail
    _, f, _, _ = _rows_long(bad={"conc": {1: {"completion_tokens": 10}}})
    assert not f["long_rows"] and not ce.passes("rows-long", t, 4, f)[0]
    _, f, _, _ = _rows_long(bad={"solo": {2: {"completion_tokens": None}}})
    assert not f["long_rows"]
    _, f, _, _ = _rows_long(prompt=1050)
    assert not f["long_rows"]
    _, f, _, _ = _rows_long(bad={"conc": {0: {"cached": 600}}})
    assert not f["cold"] and not ce.passes("rows-long", t, 4, f)[0]
    _, f, _, _ = _rows_long(top=3)
    assert not f["batch4"] and not ce.passes("rows-long", t, 4, f)[0]


def test_records_carry_completion_tokens():
    import me_radix_hit as rh
    resp = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 5}}
    saved = (me_client.http_json, rh.summarize)
    try:
        me_client.http_json = lambda url, body: (200, resp)
        rh.summarize = lambda r: {"text": "x"}
        assert ce.run_request("http://f", {"messages": []})["completion_tokens"] == 5
        resp2 = dict(resp, usage={"prompt_tokens": 9})
        me_client.http_json = lambda url, body: (200, resp2)
        assert ce.run_request("http://f", {"messages": []})["completion_tokens"] is None
    finally:
        me_client.http_json, rh.summarize = saved

    class Resp:
        def __init__(self, usage):
            self.lines = [b'data: {"choices":[{"delta":{"content":"a"}}]}\n',
                          b'data: ' + __import__("json").dumps({"choices": [], "usage": usage}).encode() + b"\n", b"data: [DONE]\n"]

        def __enter__(self):
            return iter(self.lines)

        def __exit__(self, *a):
            return False

    class Opener:
        def __init__(self, usage):
            self.usage = usage

        def open(self, req, timeout=0):
            return Resp(self.usage)

    saved_op = me_client._opener
    try:
        me_client._opener = lambda: Opener({"prompt_tokens": 7, "completion_tokens": 3})
        assert ce._stream("http://f/x", {}, None, None)["completion_tokens"] == 3
        me_client._opener = lambda: Opener({"prompt_tokens": 7})
        assert ce._stream("http://f/x", {}, None, None)["completion_tokens"] is None
    finally:
        me_client._opener = saved_op


def test_pair_verdicts_tie_unwrap_and_rows_long_ties_budget():
    import me_radix_hit as rh
    ch = lambda tok, lp: [tok, list(tok.encode()), lp]
    # solo (AR) picked "a" with margin 0.1 over "b"; the concurrent row chose "b": a near-tie
    solo = {"text": "xa", "reasoning": "", "tools": [], "finish": "stop",
            "lp": [(ch("x", -0.1), [ch("x", -0.1), ch("y", -3.0)]), (ch("a", -0.5), [ch("a", -0.5), ch("b", -0.6)])]}
    conc = dict(solo, text="xb", lp=[])
    far = {"text": "xa", "reasoning": "", "tools": [], "finish": "stop",
           "lp": [(ch("x", -0.1), [ch("x", -0.1), ch("y", -3.0)]), (ch("a", -0.1), [ch("a", -0.1), ch("b", -5.0)])]}
    v = ce.pair_verdicts(None, [solo], [conc], tie_idx=(0,))
    assert v[0][0] == "tie" and v[0][1] < rh.TIE_TOL  # no TypeError from the (tie, reason) tuple
    assert ce.pair_verdicts(None, [far], [conc], tie_idx=(0,))[0][0] == "diff"
    assert ce.pair_verdicts(None, [solo], [conc])[0][0] == "diff"  # control: row not in tie_idx
    fl = {"long_rows": True, "cold": True, "batch4": True}
    assert ce.passes("rows-long", _t(equal=3, ties=1), 4, fl)[0]
    assert not ce.passes("rows-long", _t(equal=2, ties=2), 4, fl)[0]
    assert not ce.passes("rows-long", _t(equal=3, diff=1), 4, fl)[0]
    assert not ce.passes("rows", _t(equal=3, ties=1), 4, {})[0]
