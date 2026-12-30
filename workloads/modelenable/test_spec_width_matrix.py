# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python tests of spec_width_matrix.py: fake boots (logs and response tables), no GPU, no gguf, no server."""
import http.client
import math
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_width_matrix as swm  # noqa: E402

IDS = ["p1", "p2", "p3"]
IDLE = {"free": 10, "size": 10, "loc": "device", "wait": 0.0, "ok": True, "machine_total": None, "reclaim": None}
TEXT_OK = 64


def adapt_line(conf=0.05, wide=None):
    tail = "" if wide is None else f" chosen_wide={wide}"
    return f"MG-SPEC-ADAPT m_hist=0,0,5,0,0,0,0 explore=0 cur=3 ms=1.0 conf_past4={conf:.3f}{tail}"


def init_line(w, dpas, taps="[1]"):
    return f"MG-SPEC-INIT block=16 verify_width={w} taps={taps} mask=0 dpas_min_m={dpas}"


def tier_lines(ops=swm.DPAS_OPS):
    return [f"[laiath] KERNEL-TIER op={op} dtype=IQ3_XXS tier={swm.DPAS_TIER}" for op in ops]


def vpath_line(w, n=1):
    return f"[laiath] MG-VERIFY-PATH m={w} qgate_pair={n} ffn_gate_up={n} attn_out={n} ffn_down={n}"


class Fake:
    """boot_arm stand-in. tps[(arm, prompt, cycle)] defaults to base[arm]; knobs mutate one thing per test."""

    def __init__(self, base=None, md5=None, tlen=TEXT_OK, ptok=None, conf=0.05, init_width=None,
                 extra_lines=None, drop=None, rounds=64, infra=None, ids=IDS, wide=None, text=None, degen=None,
                 init_dpas=None, tiers=None):
        self.wide = wide or {}
        self.text, self.degen, self.init_dpas, self.tiers = text or {}, degen or {}, init_dpas or {}, tiers or {}
        self.base = base or {"ar": 40.0, "w3": 50.0, "pol": 55.0}
        self.md5, self.tlen, self.ptok, self.conf = md5 or {}, tlen, ptok or {}, conf
        self.init_width, self.extra, self.drop, self.rounds = init_width or {}, extra_lines or {}, drop, rounds
        self.infra, self.ids, self.calls = infra, ids, []

    def tps(self, arm, p, cyc):
        b = self.base.get(arm, 50.0)
        return b if not isinstance(b, dict) else b[cyc]

    def __call__(self, arm, cyc, order):
        self.calls.append((arm, cyc, list(order)))
        if self.infra:
            return {"infra": self.infra}
        recs, lines, nreq = {}, [], len(order) + 2
        w, dw = swm.arm_width(arm), swm.arm_dwidth(arm)
        want = {"pol": 5, "pol0": 0}.get(arm, 1 if dw is not None else 0)
        if w is not None or dw is not None:
            lines.append(init_line(self.init_width.get(arm, w or dw), self.init_dpas.get(arm, want)))
        if arm in ("pol", "pol0"):
            lines.append(init_line(3, self.init_dpas.get(arm, want)))
        if want:
            lines += tier_lines(swm.DPAS_OPS[:self.tiers.get(arm, 4)])
        for p in order:
            if self.drop == (arm, p):
                continue
            adapt = [adapt_line(self.conf, self.wide.get(p))] if arm in ("pol", "pol0") else []
            recs[p] = {"ptok": self.ptok.get((arm, p), 100 + len(p)), "ctok": 256, "tps": self.tps(arm, p, cyc),
                       "md5": self.md5.get((arm, p, cyc), "m-" + p), "tlen": self.tlen, "rounds": self.rounds,
                       "adapt": adapt, "text": self.text.get((arm, p, cyc), "t-" + p + "x" * TEXT_OK),
                       "degen": self.degen.get((arm, p, cyc))}
            if arm != "ar":
                lines.append(f"MG-SPEC-ROUTE req=1 route=spec reason=ok active=0")
            lines += adapt
        n_adapt = nreq if arm in ("pol", "pol0") else 0
        lines += [adapt_line()] * max(0, n_adapt - sum(1 for l in lines if "MG-SPEC-ADAPT " in l))
        lines += self.extra.get(arm, [])
        first = recs.get(order[0])  # absent when the knob drops the first prompt: no bookend then
        return {"idle_pre": IDLE, "idle_post": IDLE, "recs": recs, "lines": lines, "nreq": nreq,
                "bookend": {"tps": first["tps"], "md5": first["md5"]} if first else {}}


def run(fake, arms=("ar", "w3", "pol"), cycles=2, ids=IDS):
    out = []
    rc = swm.run_matrix(list(arms), list(ids), cycles, fake, out=out.append)
    return rc, out


def find(out, prefix):
    return [l for l in out if l.startswith(prefix)]


def test_clean_run_ratios_and_done():
    rc, out = run(Fake())
    assert rc == 0, out
    assert out[-1] == "SWM_DONE prompts=3 cycles=2"
    pts = find(out, "SWM_POINT")
    assert len(pts) == 3
    assert "ratio_w3=1.250" in pts[0] and "ratio_pol=1.375" in pts[0]
    assert "md5_eq=1" in pts[0] and "drift=0.000" in pts[0]
    assert "ar_tps=40.00,40.00" in pts[0]
    for c in (1, 2):
        g = find(out, f"SWM_GEOMEAN cycle={c} ")
        assert g == [f"SWM_GEOMEAN cycle={c} ratio_w3=1.250 ratio_pol=1.375"]
    assert "SWM_CHECKS ok=1 boots=6" in out
    assert len(find(out, "SWM_IDLE pre")) == 6 and len(find(out, "SWM_IDLE post")) == 6


def test_drift_and_flip_threshold_floor():
    # cycle 2 policy tps differ by about 3.7 pct, so drift > floor on every prompt and the threshold follows the median
    fake = Fake(base={"ar": 40.0, "w3": 50.0, "pol": {1: 55.0, 2: 57.0}})
    rc, out = run(fake)
    d = (57.0 - 55.0) / 56.0
    assert f"drift={d:.3f}" in find(out, "SWM_POINT")[0]
    flip = find(out, "SWM_FLIP")[0]
    assert f"threshold={d:.3f}" in flip and "rule=hold" in flip
    # floor: zero drift gives threshold 0.020
    rc, out = run(Fake())
    assert "SWM_FLIP threshold=0.020 drift_med=0.000 rule=hold" in out


def test_flip_miss_when_policy_not_above_threshold():
    rc, out = run(Fake(base={"ar": 40.0, "w3": 50.0, "pol": 50.5}))  # +1 pct < floor 2 pct
    assert "rule=miss" in find(out, "SWM_FLIP")[0]
    assert rc == 0  # the rule is not a pass criterion


def test_md5_gate_positive_control():
    rc, out = run(Fake())
    assert rc == 0 and "md5_eq=1" in find(out, "SWM_POINT")[1]
    # mutated input: one differing md5 in an exact-group arm, one cycle -> exit 1 and md5_eq=0 on that prompt only
    for arm in ("w3", "ar"):
        rc, out = run(Fake(md5={(arm, "p2", 2): "other"}))
        assert rc == 1
        pts = find(out, "SWM_POINT")
        assert "md5_eq=0" in pts[1] and "md5_eq=1" in pts[0]
        assert not find(out, "SWM_DONE") and "SWM_CHECKS ok=0 boots=6" in out
    # the policy arm is content-only: a differing pol md5 keeps md5_eq=1 and the run green
    rc, out = run(Fake(md5={("pol", "p2", 2): "other"}))
    assert rc == 0
    pts = find(out, "SWM_POINT")
    assert "md5_eq=1" in pts[1] and "pol_eq_ar=1/2" in pts[1] and "pol_eq_ar=2/2" in pts[0]


def test_short_reply_is_not_md5_equal():
    rc, out = run(Fake(tlen=swm.MIN_TLEN - 1))
    assert rc == 1 and all("md5_eq=0" in l for l in find(out, "SWM_POINT"))
    rc, out = run(Fake(tlen=swm.MIN_TLEN))
    assert rc == 0


def test_arm_checks():
    # w3 log with an adapt line
    rc, out = run(Fake(extra_lines={"w3": [adapt_line()]}))
    assert rc == 1 and any(l.startswith("SWM_ARM arm=w3 cycle=1 ok=0") for l in out)
    assert any(l.startswith("SWM_ARM arm=w3 cycle=2 ok=0") for l in out)
    # w3 init at another width
    rc, out = run(Fake(init_width={"w3": 4}))
    assert rc == 1 and any(l.startswith("SWM_ARM arm=w3 cycle=1 ok=0") for l in out)
    # ar log with route=spec
    rc, out = run(Fake(extra_lines={"ar": ["MG-SPEC-ROUTE req=1 route=spec reason=ok active=0"]}))
    assert rc == 1 and any(l.startswith("SWM_ARM arm=ar cycle=1 ok=0") for l in out)
    # pol with fewer adapt lines than requests
    pol_init = init_line(3, 5, "[]")
    ok, detail = swm.arm_check("pol", 1, [pol_init, adapt_line()] + tier_lines(), 5)
    assert not ok and "adapt_lines=1 requests=5" in detail
    ok, _ = swm.arm_check("pol", 1, [pol_init] + [adapt_line()] * 5 + tier_lines(), 5)
    assert ok
    ok, _ = swm.arm_check("pol", 1, [init_line(4, 5, "[]")] + [adapt_line()] * 5 + tier_lines(), 5)
    assert not ok
    # clean control
    rc, out = run(Fake())
    assert all(" ok=1 " in l for l in find(out, "SWM_ARM"))


def test_prompt_token_mismatch():
    rc, out = run(Fake(ptok={("w3", "p3"): 999}))
    assert rc == 1
    assert "ptok_eq=0" in find(out, "SWM_POINT")[2] and "ptok_eq=1" in find(out, "SWM_POINT")[0]
    assert not find(out, "SWM_DONE")


def test_cycle_order_reversed():
    fake = Fake()
    run(fake)
    arms = [(a, c) for a, c, _ in fake.calls]
    assert arms == [("ar", 1), ("w3", 1), ("pol", 1), ("pol", 2), ("w3", 2), ("ar", 2)]
    assert fake.calls[0][2] == IDS and fake.calls[3][2] == list(reversed(IDS))
    assert swm.cycle_order(["a", "b"], ["x", "y"], 3) == (["a", "b"], ["x", "y"])
    assert swm.cycle_order(["a", "b"], ["x", "y"], 4) == (["b", "a"], ["y", "x"])


def test_kgate_count_and_echo():
    rc, out = run(Fake(conf=0.25))
    assert "SWM_KGATE prompts_ge_0.10=3" in out
    echoes = find(out, "SWM_ECHO prompt=p1 cycle=1 MG-SPEC-ADAPT ")
    assert len(echoes) == 1
    assert "conf_past4=0.250" in find(out, "SWM_POINT")[0]
    rc, out = run(Fake(conf=0.05))
    assert "SWM_KGATE prompts_ge_0.10=0" in out
    assert swm.adapt_conf_past4(adapt_line(0.1)) == 0.1 and swm.adapt_conf_past4("MG-SPEC-ADAPT x") is None


def test_chosen_wide_point_field():
    # One pol line per prompt per cycle (2 cycles): the point sums the field over the cycles.
    rc, out = run(Fake(conf=0.25, wide={"p1": 3}), ids=["p1", "p2"])
    pts = find(out, "SWM_POINT")
    assert re.search(r"conf_past4=0\.250 chosen_wide=6 ptok_eq=1", pts[0]), pts[0]
    assert re.search(r"conf_past4=0\.250 chosen_wide=na ptok_eq=1", pts[1]), pts[1]
    assert swm.adapt_chosen_wide(adapt_line(0.1, 3)) == 3 and swm.adapt_chosen_wide(adapt_line(0.1)) is None
    # The evidence pattern matches the echoed engine line and fails on a zero count.
    pat = re.compile(r".*MG-SPEC-ADAPT m_hist=.* conf_past4=\d\.\d{3} chosen_wide=[1-9]\d*")
    echo = find(out, "SWM_ECHO prompt=p1 cycle=1 ")[0]
    assert pat.match(echo), echo
    assert not pat.match(echo.replace("chosen_wide=3", "chosen_wide=0")), echo
    # Without the pol arm the point has no field.
    rc, out = run(Fake(), arms=("ar", "w3"))
    assert all("chosen_wide=" not in l for l in find(out, "SWM_POINT")), out


def test_width_round_ms_math():
    assert math.isclose(swm.round_ms(256, 64.0, 64), 62.5)   # 256 / 64 tok/s = 4 s over 64 rounds
    fake = Fake(base={"w2": 40.0, "w5": 64.0}, rounds=64)
    fake.init_width = {}
    rc, out = run(fake, arms=("w2", "w5"), cycles=1)
    assert rc == 0, out
    assert "SWM_WIDTH w=2 round_ms_mean=100.00" in out     # 256 / 40 / 64 = 0.1 s
    assert "SWM_WIDTH w=5 round_ms_mean=62.50" in out
    assert not find(out, "SWM_GEOMEAN cycle=1 ratio")      # no ar arm: no ratios
    assert out[-1] == "SWM_DONE prompts=3 cycles=1"
    # default arms are not all fixed widths: no SWM_WIDTH
    rc, out = run(Fake())
    assert not find(out, "SWM_WIDTH")


def test_env_allow_list_and_arm_env():
    base = {"PATH": "x", "LAIATH_OTHER": "1", "LAIATH_DFLASH2_VERIFY_WIDTH": "6", swm.ADAPT_ENV: "1"}
    pol = swm.server_env(base, "pol")
    assert pol[swm.ADAPT_ENV] == "1" and swm.WIDTH_ENV not in pol and "LAIATH_OTHER" not in pol and pol["PATH"] == "x"
    w3 = swm.server_env(base, "w3")
    assert w3[swm.WIDTH_ENV] == "3" and swm.ADAPT_ENV not in w3
    ar = swm.server_env(base, "ar")
    assert swm.WIDTH_ENV not in ar and swm.ADAPT_ENV not in ar and "LAIATH_OTHER" not in ar
    # strip_env with the arm's allow list keeps exactly those names
    kept = swm.me_client.strip_env(base, allow=swm.arm_allow("w3"))
    assert "LAIATH_DFLASH2_VERIFY_WIDTH" in kept and "LAIATH_OTHER" not in kept and swm.ADAPT_ENV not in kept
    # mutated allow-list drops the name
    assert "LAIATH_DFLASH2_VERIFY_WIDTH" not in swm.me_client.strip_env(base, allow=[])


def test_parse_arms():
    assert swm.parse_arms("ar,w3,pol") == ["ar", "w3", "pol"]
    assert swm.parse_arms("w2,w8") == ["w2", "w8"]
    for bad in ("w1", "w9", "x", "ar,ar", ""):
        try:
            swm.parse_arms(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_done_absent_when_an_arm_is_missing():
    rc, out = run(Fake(drop=("pol", "p2")))
    assert rc == 1
    assert not find(out, "SWM_DONE") and find(out, "SWM_MISSING prompt=p2 arm=pol cycle=1")
    assert "SWM_CHECKS ok=0 boots=6" in out
    assert "pol_tps=na,na" in find(out, "SWM_POINT")[1]


def test_infra_exit_75_and_trend_heatsoak():
    rc, out = run(Fake(infra="server-not-ready"))
    assert rc == 75 and out == ["INFRA server-not-ready arm=ar cycle=1"]
    # bookend repeat 20 pct slower than the first measured prompt
    fake = Fake()
    orig = fake.__call__
    def slow(arm, cyc, order):
        r = orig(arm, cyc, order)
        r["bookend"] = dict(r["bookend"], tps=r["bookend"]["tps"] * 0.8)
        return r
    rc, out = run(slow)
    assert re.search(r"SWM_TREND arm=ar cycle=1 first=40.00 last=32.00 ratio=0.800", "\n".join(out))
    assert find(out, "SWM_HEATSOAK arm=ar cycle=1 ratio=0.800")
    rc, out = run(Fake())
    assert find(out, "SWM_TREND") and not find(out, "SWM_HEATSOAK")


def test_busy_post_idle_is_inconclusive():
    fake = Fake()
    orig = fake.__call__
    def busy(arm, cyc, order):
        r = orig(arm, cyc, order)
        r["idle_post"] = dict(IDLE, ok=False)
        return r
    rc, out = run(busy)
    assert rc == 75 and any(l.startswith("INFRA idle-read-failed") for l in out)


def test_prompt_matrix_order_and_sources():
    words = ["a", "b", "c"]
    sweep = {"4K": {"content": "review text"}}
    m = swm.prompt_matrix(words, sweep)
    assert [x[0] for x in m] == ["code-short", "prose-short", "salad-512-s1", "salad-3584-s1", "salad-7680-s1",
                                 "review-4K"]
    assert m[0][1] == swm.CODE and m[5][1] == "review text"


def test_lengths_option_ids_limits_and_default_matrix():
    assert swm.parse_lengths("1024,,65536") == [1024, 65536]
    for bad in ("", ",", "x", "8"):
        try:
            swm.parse_lengths(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_lengths accepted {bad!r}")
    words = ["a", "b", "c"]
    ids = [i for i, _ in swm.length_prompts(words, [1024, 65536])]
    assert ids == ["salad-1024", "salad-65536"]
    assert swm.length_prompts(words, [512])[0][1] == swm.prompt_matrix(words, {"4K": {"content": "r"}})[2][1]
    assert swm.server_limits([]) == (8192, 544)
    assert swm.server_limits([4096]) == (8192, 544)
    ctx, pool = swm.server_limits([65536])
    assert ctx >= 65536 + swm.MAX_TOKENS and pool == ctx // 16 + 32
    argv = swm.set_server_flag(["--pool-blocks", "544", "--max-concurrent", "1"], "--pool-blocks", pool)
    assert argv == ["--max-concurrent", "1", "--pool-blocks", str(pool)]
    assert swm.route_counts(["x route=spec reason=ok", "route=ar reason=len", "none"]) == {"spec": 1, "ar": 1}


def test_step45_line():
    def go(tps, arms):
        return run(Fake(base=dict(zip(arms, tps))), arms=arms, cycles=1)
    rc, out = go((80.0, 64.0), ("w4", "w5"))
    assert "SWM_STEP45 ms=12.50 seed_ms=18.60 cut_ms=11.16 below_seed=0" in out
    rc, out = go((80.0, 72.0), ("w4", "w5"))
    line = "SWM_STEP45 ms=5.56 seed_ms=18.60 cut_ms=11.16 below_seed=1"
    assert line in out
    last_w = max(k for k, l in enumerate(out) if l.startswith("SWM_WIDTH"))
    assert last_w < out.index(line) < out.index("SWM_CHECKS ok=1 boots=2")
    assert out[-1] == "SWM_DONE prompts=3 cycles=1"
    rc, out = go((40.0, 64.0), ("w2", "w5"))
    assert not find(out, "SWM_STEP45")
    rc, out = run(Fake(), cycles=1)
    assert not find(out, "SWM_STEP45") and not find(out, "SWM_STEPS")
    five = ("w4", "w5", "w6", "w7", "w8")
    rc, out = go((80.0, 72.0, 66.0, 61.0, 57.0), five)
    assert "SWM_STEPS from=4 to=8 ms=5.56,5.05,4.97,4.60 cut_ms=11.16 all_below=1" in out
    rc, out = go((80.0, 72.0, 50.0, 48.0, 46.0), five)
    assert "SWM_STEPS from=4 to=8 ms=5.56,24.44,3.33,3.62 cut_ms=11.16 all_below=0" in out
    rc, out = go((80.0, 72.0, 57.0), ("w4", "w5", "w8"))
    assert find(out, "SWM_STEP45") and not find(out, "SWM_STEPS")


def test_wide_arm_check():
    init = init_line(8, 0)
    tail = "adapt_lines=0 tiers=0/4 declined=0"
    ok, detail = swm.arm_check("w8", 1, [init], 8)
    assert ok and detail == f"init=1 dpas=0 {tail}"
    # a stale line the engine may still print is ignored
    ok, detail = swm.arm_check("w8", 1, [init, vpath_line(8, 2)], 8)
    assert ok and detail == f"init=1 dpas=0 {tail}"
    ok, detail = swm.arm_check("w5", 1, [init_line(4, 0)], 8)
    assert not ok and detail == f"init=0 dpas=na {tail}"
    ok, detail = swm.arm_check("w4", 1, [init_line(4, 0)], 8)
    assert ok and detail == f"init=1 dpas=0 {tail}"
    ok, detail = swm.arm_check("w3", 1, [init_line(3, 0)], 8)
    assert ok and detail == f"init=1 dpas=0 {tail}"
    rc, out = run(Fake(base={"w5": 60.0, "w8": 50.0}), arms=("w5", "w8"), cycles=1)
    assert rc == 0 and not any("vpath" in l for l in find(out, "SWM_ARM")), out


def test_request_defects():
    # (i) a defect on the second arm
    calls = []
    inner = Fake()

    def boot(arm, cyc, order):
        calls.append(arm)
        if len(calls) == 2:
            return {"defect": "warmup conn RemoteDisconnected: x", "defect_at": "warmup"}
        return inner(arm, cyc, order)
    rc, out = run(boot, cycles=1)
    assert rc == 1
    assert "SWM_MISSING prompt=warmup arm=w3 cycle=1 warmup conn RemoteDisconnected: x" in out
    assert out[-1] == "SWM_CHECKS ok=0 boots=2" and len(calls) == 2

    # (ii) boot_arm_real: a timeout on the second measured prompt ends the boot
    sent, stops = [], []

    class Proc:
        pid = 999999999

        def poll(self):
            return None

    class Srv:
        base = "http://x"
        proc = Proc()

        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

        def wait_ready(self):
            return True

        def snapshot(self):
            return []

        def stop(self):
            stops.append(1)

    def fake_req(srv, rid, content, **kw):
        sent.append(rid)
        if rid.endswith("-b"):
            return {"err": "timeout 600s state=D wchan=x"}, []
        return {"tps": 1.0, "md5": "m", "tlen": 64, "ptok": 1, "ctok": 256}, []
    saved = (swm.me_client.Server, swm.mpr.idle_read, swm.mpr.machine_total_bytes, swm.one_request, swm.stop_bounded)
    try:
        swm.me_client.Server = Srv
        swm.mpr.idle_read = lambda *a, **k: IDLE
        swm.mpr.machine_total_bytes = lambda: None
        swm.one_request = fake_req
        swm.stop_bounded = lambda srv: (stops.append(1), "")[1]
        ns = type("A", (), dict(idle_margin_bytes=0, idle_poll_s=0, idle_wait_s=0, thermal_start_c=0, draft="d",
                                exe="e", gguf="g"))()
        res = swm.boot_arm_real(ns, "w3", 1, ["a", "b", "c"], {}, [("a", "x"), ("b", "y"), ("c", "z")], [],
                                Path("."), None)
    finally:
        (swm.me_client.Server, swm.mpr.idle_read, swm.mpr.machine_total_bytes, swm.one_request,
         swm.stop_bounded) = saved
    assert res["defect_at"] == "b" and res["defect"].startswith("timeout")
    assert sent == ["w3-c1-warm", "w3-c1-a", "w3-c1-b"] and len(stops) == 1

    # (iii) an earlier arm failure is not masked by a later infrastructure exit
    calls.clear()
    broken = Fake(drop=("ar", "p1"))

    def boot3(arm, cyc, order):
        calls.append(arm)
        if len(calls) == 2:
            return {"infra": "gpu-busy", "idle_pre": IDLE}
        return broken(arm, cyc, order)
    rc, out = run(boot3, cycles=1)
    assert rc == 1 and any(l.startswith("INFRA gpu-busy") for l in out), out
    assert out[-1] == "SWM_CHECKS ok=0 boots=2"
    # (iv) a server that did not come up on the first arm is still inconclusive
    rc, out = run(Fake(infra="server-not-ready"))
    assert rc == 75


def _real_boot_run(fail_rid_suffix, not_ready=False):
    """Run run_matrix over boot_arm_real with a live fake server; the request ending in fail_rid_suffix gets an HTTP error."""
    class Proc:
        pid = 999999999

        def poll(self):
            return None

    class Srv:
        base = "http://x"
        proc = Proc()

        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

        def wait_ready(self):
            return not not_ready

        def snapshot(self):
            return []

        def stop(self):
            pass

    def fake_req(srv, rid, content, **kw):
        if fail_rid_suffix and rid.endswith(fail_rid_suffix):
            return {"err": "HTTP 500: x"}, []
        return {"tps": 1.0, "md5": "m", "tlen": 64, "ptok": 1, "ctok": 256}, []
    saved = (swm.me_client.Server, swm.mpr.idle_read, swm.mpr.machine_total_bytes, swm.one_request, swm.stop_bounded)
    out = []
    try:
        swm.me_client.Server = Srv
        swm.mpr.idle_read = lambda *a, **k: IDLE
        swm.mpr.machine_total_bytes = lambda: None
        swm.one_request = fake_req
        swm.stop_bounded = lambda srv: ""
        ns = type("A", (), dict(idle_margin_bytes=0, idle_poll_s=0, idle_wait_s=0, thermal_start_c=0, draft="d",
                                exe="e", gguf="g"))()
        matrix = [("a", "x"), ("b", "y")]

        def boot(arm, cyc, order):
            return swm.boot_arm_real(ns, arm, cyc, order, {}, matrix, [], Path("."), None)
        rc = swm.run_matrix(["ar"], ["a", "b"], 1, boot, out=out.append)
    finally:
        (swm.me_client.Server, swm.mpr.idle_read, swm.mpr.machine_total_bytes, swm.one_request,
         swm.stop_bounded) = saved
    return rc, out


def test_http_error_on_ready_server():
    # (k) an HTTP error on the warm-up of a ready server is a request defect
    rc, out = _real_boot_run("-warm")
    assert rc == 1
    assert any(l.startswith("SWM_MISSING prompt=warmup") and "HTTP 500" in l for l in out), out
    assert not any(l.startswith("INFRA") for l in out), out
    # (l) the same on the bookend
    rc, out = _real_boot_run("-bookend")
    assert rc == 1
    assert any(l.startswith("SWM_MISSING prompt=bookend") and "HTTP 500" in l for l in out), out
    assert not any(l.startswith("SWM_DONE") for l in out), out
    # (m) positive control: a server that is not ready stays inconclusive
    rc, out = _real_boot_run(None, not_ready=True)
    assert rc == 75, out


def test_stop_bounded():
    saved = swm.STOP_WAIT_S
    swm.STOP_WAIT_S = 0.01

    class P:
        def __init__(self, mode):
            self.mode, self.killed, self.dead, self.pid = mode, False, False, 999999999

        def poll(self):
            return 0 if self.dead else None

        def terminate(self):
            self.dead = self.mode == "term"

        def kill(self):
            self.killed = True

        def wait(self, timeout):
            if self.dead or (self.mode == "kill" and self.killed):
                self.dead = True
                return 0
            raise subprocess.TimeoutExpired("x", timeout)

    class S:
        def __init__(self, proc):
            self.proc, self.stops = proc, 0

        def stop(self):
            self.stops += 1
    try:
        s = S(P("term"))
        assert swm.stop_bounded(s) == "" and s.stops == 1 and not s.proc.killed
        s = S(P("kill"))
        assert swm.stop_bounded(s) == "" and s.proc.killed and s.stops == 1
        s = S(P("never"))
        r = swm.stop_bounded(s)
        assert r.startswith("stop=unkillable state=") and s.stops == 0
    finally:
        swm.STOP_WAIT_S = saved


def test_request_timeout_err():
    lsn = socket.socket()
    lsn.bind(("127.0.0.1", 0))
    lsn.listen(1)
    held = []

    def accept():
        try:
            held.append(lsn.accept()[0])
        except OSError:
            pass
    threading.Thread(target=accept, daemon=True).start()

    class Srv:
        base = f"http://127.0.0.1:{lsn.getsockname()[1]}"
        proc = type("P", (), {"pid": 999999999})()

        def snapshot(self):
            return []
    saved = swm.REQ_TIMEOUT_S
    swm.REQ_TIMEOUT_S = 0.5
    before = socket.getdefaulttimeout()
    try:
        t0 = time.time()
        rec, _ = swm.one_request(Srv(), "r", "hi")
        assert time.time() - t0 < 5
        assert rec["err"].startswith("timeout 0.5s state="), rec
        assert socket.getdefaulttimeout() == before
    finally:
        swm.REQ_TIMEOUT_S = saved
        for c in held:
            c.close()
        lsn.close()
    orig = swm.me_client.http_json
    try:
        for exc, want in ((urllib.error.URLError(ConnectionRefusedError()), "conn URLError:"),
                          (http.client.IncompleteRead(b""), "conn IncompleteRead:")):
            def boom(*a, _e=exc, **k):
                raise _e
            swm.me_client.http_json = boom
            rec, _ = swm.one_request(Srv(), "r", "hi")
            assert rec["err"].startswith(want), rec
    finally:
        swm.me_client.http_json = orig
    assert swm.proc_state(999999999) == "state=na wchan=na"


# ---- DPAS arms and reply groups -----------------------------------------------------------------------------------

def test_parse_arms_dpas():
    assert swm.parse_arms("ar,w3,w4d,w8d,pol0,pol") == ["ar", "w3", "w4d", "w8d", "pol0", "pol"]
    assert swm.arm_dwidth("w5d") == 5 and swm.arm_dwidth("w5") is None and swm.arm_dwidth("pol0") is None
    assert swm.arm_width("w5d") is None and swm.arm_width("pol0") is None and swm.arm_width("w5") == 5
    for bad in ("w1d", "w9d", "wd", "pol1", "w3dd", "pol0,pol0"):
        try:
            swm.parse_arms(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_server_env_dpas():
    base = {"PATH": "x", "LAIATH_OTHER": "1", swm.DPAS_ENV: "7", swm.WIDTH_ENV: "6", swm.ADAPT_ENV: "1"}
    assert swm.DPAS_ENV == "LAIATH_MUSE_GLIMMER_VERIFY_DPAS_MIN_M"
    assert swm.arm_env_vars("w5d") == {swm.WIDTH_ENV: "5", swm.DPAS_ENV: "1"}
    assert swm.arm_env_vars("pol0") == {swm.ADAPT_ENV: "1", swm.DPAS_ENV: "0"}
    assert swm.arm_env_vars("pol") == {swm.ADAPT_ENV: "1"}
    e = swm.server_env(base, "w5d")
    assert e[swm.WIDTH_ENV] == "5" and e[swm.DPAS_ENV] == "1" and swm.ADAPT_ENV not in e and "LAIATH_OTHER" not in e
    e = swm.server_env(base, "pol0")
    assert e[swm.ADAPT_ENV] == "1" and e[swm.DPAS_ENV] == "0" and swm.WIDTH_ENV not in e
    # the engine default stays in force for pol, ar and plain widths: the knob is unset, not inherited
    for arm in ("pol", "ar", "w3"):
        assert swm.DPAS_ENV not in swm.server_env(base, arm), arm
    # mutated allow-list: the DPAS name is dropped by strip_env
    assert swm.DPAS_ENV not in swm.me_client.strip_env(base, allow=[swm.WIDTH_ENV])


def test_arm_check_dpas():
    four = tier_lines()
    # w3 (fixed width): dpas_min_m 0, no tier line
    ok, d = swm.arm_check("w3", 1, [init_line(3, 0)], 8)
    assert ok, d
    assert not swm.arm_check("w3", 1, [init_line(3, 1)], 8)[0]
    assert not swm.arm_check("w3", 1, [init_line(3, 0)] + four[:1], 8)[0]
    # pol0 is the policy branch: width 3 init, one adapt line per request, dpas_min_m 0, no tier line
    ok, d = swm.arm_check("pol0", 1, [init_line(3, 0)] + [adapt_line()] * 5, 5)
    assert ok and d == "init=1 dpas=0 adapt_lines=5 requests=5 tiers=0/4 declined=0", d
    assert not swm.arm_check("pol0", 1, [init_line(3, 0)] + [adapt_line()] * 4, 5)[0]
    assert not swm.arm_check("pol0", 1, [init_line(3, 5)] + [adapt_line()] * 5, 5)[0]
    assert not swm.arm_check("pol0", 1, [init_line(3, 0)] + [adapt_line()] * 5 + four, 5)[0]
    # pol: dpas_min_m 5 and four distinct tier lines
    pol = [init_line(3, 5)] + [adapt_line()] * 5
    ok, d = swm.arm_check("pol", 1, pol + four, 5)
    assert ok and d.endswith("tiers=4/4 declined=0"), d
    for k in range(4):
        assert not swm.arm_check("pol", 1, pol + four[:k], 5)[0], k       # 1..3 of 4 lines (and 0) fail
    assert not swm.arm_check("pol", 1, pol + [four[0]] * 4, 5)[0]          # four copies of one op are not four ops
    assert not swm.arm_check("pol", 1, [init_line(3, 0)] + [adapt_line()] * 5 + four, 5)[0]
    # wNd: width N init, dpas_min_m 1, no adapt line, four tier lines
    wd = [init_line(5, 1)]
    ok, d = swm.arm_check("w5d", 1, wd + four, 8)
    assert ok and d == "init=1 dpas=1 adapt_lines=0 tiers=4/4 declined=0", d
    assert not swm.arm_check("w5d", 1, wd + four[:1], 8)[0]
    assert not swm.arm_check("w5d", 1, wd, 8)[0]
    assert not swm.arm_check("w5d", 1, [init_line(4, 1)] + four, 8)[0]
    assert not swm.arm_check("w5d", 1, wd + four + [adapt_line()], 8)[0]
    # whole-token read: 10 and 15 are not 1
    for n in (10, 15, 16):
        ok, d = swm.arm_check("w5d", 1, [init_line(5, n)] + four, 8)
        assert not ok and f"dpas={n} " in d, d
    ok, _ = swm.arm_check("w5d", 1, ["MG-SPEC-INIT block=16 verify_width=5 taps=[1] dpas_min_m=1"] + four, 8)
    assert ok
    assert swm.init_dpas_min_m("x verify_width=5 dpas_min_m=1") == 1 and swm.init_dpas_min_m("x dpas_min_m=12 y") == 12
    assert swm.init_dpas_min_m("x") is None
    # the check reaches the run: a 1-of-4 tier arm fails the matrix
    rc, out = run(Fake(tiers={"w5d": 1}), arms=("w5d", "w6d"), cycles=1)
    assert rc == 1 and any(l.startswith("SWM_ARM arm=w5d cycle=1 ok=0") for l in out) and "tiers=1/4" in "\n".join(out)
    rc, out = run(Fake(), arms=("ar", "w3", "w5d", "pol0", "pol"), cycles=1)
    assert rc == 0, out


def test_arm_check_declined():
    four = tier_lines()
    done_ok = "MG-SPEC-DONE req=1 rounds=64 declined=0"
    decl = "MG-SPEC-DECLINED req=2 rc=-1"
    cases = {"pol": [init_line(3, 5)] + [adapt_line()] * 5 + four, "pol0": [init_line(3, 0)] + [adapt_line()] * 5,
             "w5d": [init_line(5, 1)] + four}
    for arm, base in cases.items():
        assert swm.arm_check(arm, 1, base + [done_ok], 5)[0], arm           # control: declined=0 passes
        ok, d = swm.arm_check(arm, 1, base + [done_ok, decl], 5)
        assert not ok and d.endswith("declined=1"), (arm, d)
        ok, d = swm.arm_check(arm, 1, base + ["MG-SPEC-DONE req=1 rounds=64 declined=1"], 5)
        assert not ok and d.endswith("declined=1"), (arm, d)
        assert not swm.arm_check(arm, 1, base + ["MG-SPEC-DONE req=1 rounds=64"], 5)[0], arm   # field missing
    assert not swm.arm_check("w3", 1, [init_line(3, 0), decl], 5)[0]
    assert swm.arm_check("ar", 1, [decl], 5)[0]      # ar is unchanged


def _pts(out):
    return find(out, "SWM_POINT")


def test_point_groups():
    arms = ("ar", "w3", "pol0", "pol", "w4d", "w5d")
    rc, out = run(Fake(), arms=arms, cycles=2)
    assert rc == 0, out
    for l in _pts(out):
        assert re.search(r"ptok_eq=1 md5_eq=1 dmd5_eq=1 pol_eq_ar=2/2 dpas_ok=1 div_ar=eq$", l), l
    # exact group strict: ar, w3 and pol0 each fail the point alone
    for arm in ("ar", "w3", "pol0"):
        rc, out = run(Fake(md5={(arm, "p2", 1): "x"}), arms=arms, cycles=2)
        assert rc == 1 and "md5_eq=0" in _pts(out)[1] and "md5_eq=1" in _pts(out)[0], arm
    # DPAS group strict: a differing wNd md5 fails dmd5_eq, md5_eq stays 1
    rc, out = run(Fake(md5={("w5d", "p2", 2): "x"}), arms=arms, cycles=2)
    assert rc == 1 and "md5_eq=1 dmd5_eq=0" in _pts(out)[1] and "dmd5_eq=1" in _pts(out)[0]
    # pol is content-only: differing md5 passes and is counted
    rc, out = run(Fake(md5={("pol", "p3", 1): "x", ("pol", "p3", 2): "y"}), arms=arms, cycles=2)
    assert rc == 0 and "pol_eq_ar=0/2" in _pts(out)[2], out
    # dpas_ok: a degenerate pol or wNd reply, or a short one
    for arm in ("pol", "w4d"):
        rc, out = run(Fake(degen={(arm, "p1", 1): "leaked control token '<eos>'"}), arms=arms, cycles=2)
        assert rc == 1 and "dpas_ok=0" in _pts(out)[0] and "dpas_ok=1" in _pts(out)[1], arm
    # a degenerate reply of a non-judged arm does not enter dpas_ok
    rc, out = run(Fake(degen={("w3", "p1", 1): "x"}), arms=arms, cycles=2)
    assert rc == 0 and "dpas_ok=1" in _pts(out)[0]
    # na handling: groups with no arm
    rc, out = run(Fake(), arms=("ar", "w3"), cycles=1)
    assert rc == 0 and re.search(r"md5_eq=1 dmd5_eq=na pol_eq_ar=na dpas_ok=na div_ar=na$", _pts(out)[0]), out
    rc, out = run(Fake(), arms=("pol", "w5d"), cycles=1)
    assert rc == 0 and re.search(r"md5_eq=na dmd5_eq=1 pol_eq_ar=na dpas_ok=1 div_ar=na$", _pts(out)[0]), out
    rc, out = run(Fake(), arms=("ar", "pol"), cycles=1)
    assert rc == 0 and re.search(r"md5_eq=1 dmd5_eq=na pol_eq_ar=1/1 dpas_ok=1 div_ar=eq$", _pts(out)[0]), out


def test_point_div_ar():
    base = "t-p1" + "x" * TEXT_OK
    arms = ("ar", "pol", "w5d")
    # equal replies
    rc, out = run(Fake(), arms=arms, cycles=1)
    assert "div_ar=eq" in _pts(out)[0]
    # the smallest first-differing offset over the pol and wNd replies
    other = base[:10] + "Q" + base[11:]
    later = base[:40] + "Q" + base[41:]
    rc, out = run(Fake(text={("pol", "p1", 1): later, ("w5d", "p1", 1): other}), arms=arms, cycles=1)
    assert rc == 0 and _pts(out)[0].endswith("div_ar=10"), _pts(out)[0]
    rc, out = run(Fake(text={("pol", "p1", 1): later}), arms=arms, cycles=1)
    assert _pts(out)[0].endswith("div_ar=40") and _pts(out)[1].endswith("div_ar=eq")
    # a prefix differs at the shorter length; informational: never fails the run
    rc, out = run(Fake(text={("pol", "p1", 1): base[:20]}), arms=arms, cycles=1)
    assert rc == 0 and _pts(out)[0].endswith("div_ar=20")
    assert swm.first_diff("abc", "abc") is None and swm.first_diff("abc", "abd") == 2 and swm.first_diff("ab", "abc") == 2
    # no ar arm: na
    rc, out = run(Fake(), arms=("pol", "w5d"), cycles=1)
    assert _pts(out)[0].endswith("div_ar=na")


def test_width_line_dpas():
    five = ("w4d", "w5d", "w6d", "w7d", "w8d")
    rc, out = run(Fake(base=dict(zip(five, (80.0, 72.0, 66.0, 61.0, 57.0)))), arms=five, cycles=1)
    assert rc == 0, out
    lines = find(out, "SWM_WIDTH")
    assert [l.split()[1] for l in lines] == [f"w={k}d" for k in range(4, 9)], lines
    assert not find(out, "SWM_STEP45") and not find(out, "SWM_STEPS")      # step lines read plain widths only
    # w5 and w5d together: two lines, no collision
    rc, out = run(Fake(base={"w5": 64.0, "w5d": 40.0}), arms=("w5", "w5d"), cycles=1)
    assert rc == 0, out
    assert find(out, "SWM_WIDTH") == ["SWM_WIDTH w=5 round_ms_mean=62.50", "SWM_WIDTH w=5d round_ms_mean=100.00"], out
    # an arm that is neither wN nor wNd (pol) keeps the block off
    rc, out = run(Fake(), arms=("w5d", "pol"), cycles=1)
    assert not find(out, "SWM_WIDTH")
    # one_request keeps text and verdict
    rec, _ = _one_request_resp({"choices": [{"message": {"reasoning_content": "a b", "content": "<eos>"}}],
                                "usage": {"prompt_tokens": 3, "completion_tokens": 2}}, ("<eos>",))
    assert rec["text"] == "a b\x00<eos>" and rec["degen"].startswith("leaked control token")
    rec, _ = _one_request_resp({"choices": [{"message": {"content": "fine"}}], "usage": {}}, ("<eos>",))
    assert rec["degen"] is None and rec["tlen"] == 5


def _one_request_resp(resp, markers):
    class Srv:
        base = "http://x"
        proc = type("P", (), {"pid": 999999999})()

        def snapshot(self):
            return []
    orig = swm.me_client.http_json
    swm.me_client.http_json = lambda *a, **k: (200, resp)
    try:
        return swm.one_request(Srv(), "r", "hi", markers=markers)
    finally:
        swm.me_client.http_json = orig
