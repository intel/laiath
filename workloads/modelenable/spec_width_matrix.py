#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prompt-matrix speedup driver for the muse-glimmer speculative decode: decode tok/s per prompt with the drafter off
(arm `ar`), at a fixed verify width (arm `w<k>`, LAIATH_DFLASH2_VERIFY_WIDTH=<k>) and with the adaptive knob
(arm `pol`, LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE=1, width knob absent), all on one laiath-api binary. Two more kinds of arm
exercise the DPAS verify path (LAIATH_MUSE_GLIMMER_VERIFY_DPAS_MIN_M): `w<k>d` is a fixed width k with the DPAS path on at
every width, `pol0` is the adaptive policy with the DPAS path off. Replies are compared in two groups: arms `ar`, `w<k>` and
`pol0` must agree exactly (md5_eq), arms `w<k>d` must agree with each other (dmd5_eq); `pol` and `w<k>d` replies only need
to be long and not degenerate (dpas_ok) and are compared with `ar` informationally (pol_eq_ar, div_ar).

    spec_width_matrix.py --exe <laiath-api> --gguf <target> --draft <drafter> --out <dir>
                         [--arms ar,w3,pol] [--prompts <ids>] [--cycles 2]

Every (cycle, arm) is one server boot. Odd cycles run the arms in the given order and the prompts in matrix order;
even cycles reverse both. Each boot: idle read, thermal start gate, one unmeasured warm-up (the cycle's first prompt),
the measured prompts, a bookend repeat of the first measured prompt, idle read. Requests are greedy, 256 tokens,
thinking at the template default. The adaptive policy keeps its state between the prompts of a boot.

Lines: SWM_IDLE, SWM_TREND, SWM_HEATSOAK, SWM_ARM, SWM_ECHO, SWM_POINT (ends with md5_eq, dmd5_eq, pol_eq_ar, dpas_ok,
div_ar), SWM_GEOMEAN, SWM_FLIP, SWM_KGATE, SWM_WIDTH (w=<k> or w=<k>d), SWM_STEP45, SWM_STEPS (round-time steps between
consecutive fixed widths), SWM_CHECKS, SWM_DONE (last, only when every point has every arm in every cycle and the checks
pass).
Exit: 0 SWM_DONE printed; 1 a reply differs across arms or cycles, an arm check failed, a prompt-token mismatch or a
missing arm, a request failed, died or timed out on a server that came up ready (warm-up, measured or bookend), a
server that survived SIGKILL, or an infrastructure exit after an earlier arm failed; 75 a server did not boot, the GPU is busy or the idle read failed (inconclusive).
The prompt definitions below are copied from the accept-length diagnosis probe: its two fixed code and prose prompts
and the salad and review prompts built from the perf-sweep prompt file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import http.client
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_client  # noqa: E402
import me_perf_roofline as mpr  # noqa: E402

EXIT_INFRA = 75
MIN_TLEN = 32          # shorter replies make the md5 comparison vacuous
MAX_TOKENS = 256
# Liveness bound of one request: the slowest measured request of this matrix is about 16 s (7793-token prompt: prefill
# 5.2 s, then 256 tokens at 23.7 tok/s at width 8) and a whole boot with six prompts took 127-186 s including load, so
# 600 s is far above any legal request, first-use costs of a fresh boot included; a longer request is a hang.
REQ_TIMEOUT_S = 600
# Liveness bound of a server stop: the following idle read already waits for the device memory release, so this only
# has to exceed the engine's own exit after SIGTERM, which is a process teardown and not device work.
STOP_WAIT_S = 60
DRIFT_FLOOR = 0.02     # floor of both the flip threshold and the per-prompt policy tolerance
KGATE_CONF = 0.10
# 18.6 = the 4->5 round-time step of the old 4+N verify tile, measured at fixed verify widths 4 and 5 on this six-prompt
# matrix (mean round time 46.5 ms and 65.1 ms, round ms = 256 / decode tok/s / rounds, greedy, 256 tokens); per prompt
# the step was 18.3-18.8 ms, so the paired per-prompt step spreads about +-0.3 ms.
# 0.6 = the cut fraction of the 4->5 step: a width 5 on the old tile steps 18.3 ms or more from width 4, about 7 ms
# above the cut 11.16 ms, while a one-decode kernel on its per-op target would step about 6-7 ms (GEMV slope about
# 3.4 ms per row plus about 2.3-3.6 ms of non-GEMV work per row). Past width 5 the old tile adds only about 3-5 ms per
# row (means 69.9, 73.15, 78.08 ms at widths 6, 7, 8), so no time step separates an old-tile width 7 or 8 from a
# one-decode one; the consecutive step line is a coarse cross-check only. No width 5..8 one-decode verify kernel
# ships, so both step lines are informational and no exit depends on them.
SEED_STEP45_MS = 18.6
STEP_CUT = 0.6
HEATSOAK_RATIO = 0.90
ADAPT_ENV = "LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE"
WIDTH_ENV = "LAIATH_DFLASH2_VERIFY_WIDTH"
# The engine reads the smallest verify width that takes the DPAS path: 1 = every width, 0 = off, unset = engine default 5.
DPAS_ENV = "LAIATH_MUSE_GLIMMER_VERIFY_DPAS_MIN_M"
DPAS_POL_MIN_M = 5     # engine default of the knob, what arm `pol` runs with
# Ops that print a KERNEL-TIER line with the DPAS tier once the first DPAS verify call succeeded.
DPAS_OPS = ("verify_q_gate", "verify_ffn_gate_up", "verify_attn_out", "verify_ffn_down")
DPAS_TIER = "muse_glimmer_verify_dpas"

CODE = ("Write a complete Python module that implements a binary search tree class with insert, delete, search, "
        "min, max and in-order traversal methods. Include type hints and a docstring for every method.")
PROSE = ("Explain in detail, in plain English prose, how a steam locomotive works, from the firebox to the wheels. "
         "Write at least 600 words and do not use lists or headings.")


def prompt_matrix(words, sweep):
    """[(id, content)] in matrix order; words = filler words, sweep = the perf-sweep prompt file."""
    return [
        ("code-short", CODE),
        ("prose-short", PROSE),
        ("salad-512-s1", mpr.build_prompt(words, 512, 1)),
        ("salad-3584-s1", mpr.build_prompt(words, 3584, 1)),
        ("salad-7680-s1", mpr.build_prompt(words, 7680, 1)),
        ("review-4K", sweep["4K"]["content"]),
    ]


def parse_lengths(text):
    """'1024,2048' -> [1024, 2048]; ValueError on an empty list, a non-integer or a value below 64."""
    out = []
    for x in text.split(","):
        if not x:
            continue
        n = int(x)
        if n < 64:
            raise ValueError(f"--lengths value {n} is below 64")
        out.append(n)
    if not out:
        raise ValueError("--lengths is empty")
    return out


def length_prompts(words, lengths):
    """[(salad-<N>, prompt)] built like the fixed salad prompts (seed 1)."""
    return [(f"salad-{n}", mpr.build_prompt(words, n, 1)) for n in lengths]


POOL_BLOCK_TOKENS = 16   # the default --max-ctx 8192 with --pool-blocks 544 is 8192 / 16 + 32 blocks


def server_limits(lengths):
    """(max_ctx, pool_blocks) for the server: the default pair unless a length needs more room for prompt + decode."""
    ctx = 8192
    if lengths:
        need = max(lengths) + MAX_TOKENS
        ctx = max(ctx, -(-need // 1024) * 1024)
    return ctx, ctx // POOL_BLOCK_TOKENS + 32


def set_server_flag(argv, flag, value):
    """argv with `flag value` replaced (manifest value dropped) or appended."""
    out, skip = [], False
    for i, x in enumerate(argv):
        if skip:
            skip = False
        elif x == flag:
            skip = True
        elif not (isinstance(x, str) and x.startswith(flag + "=")):
            out.append(x)
    return out + [flag, str(value)]


def route_counts(lines):
    """{route: count} over the `route=<name>` tokens of the server log lines (the route taken per request)."""
    cnt = {}
    for l in lines:
        for m in re.finditer(r"route=(\w+)", l):
            cnt[m.group(1)] = cnt.get(m.group(1), 0) + 1
    return cnt


# ---- arms -----------------------------------------------------------------------------------------------------

def parse_arms(text):
    arms = [x for x in text.split(",") if x]
    if not arms or len(set(arms)) != len(arms):
        raise ValueError(f"--arms needs distinct names, got {text!r}")
    for a in arms:
        if a in ("ar", "pol", "pol0"):
            continue
        m = re.fullmatch(r"w(\d+)d?", a)
        if not m or not 2 <= int(m.group(1)) <= 8:
            raise ValueError(f"unknown arm {a!r} (ar, pol, pol0, w2..w8, w2d..w8d)")
    return arms


def arm_width(arm):
    """N of a plain fixed-width arm `wN`, else None."""
    return int(arm[1:]) if re.fullmatch(r"w\d+", arm) else None


def arm_dwidth(arm):
    """N of a DPAS fixed-width arm `wNd`, else None."""
    return int(arm[1:-1]) if re.fullmatch(r"w\d+d", arm) else None


def arm_env_vars(arm):
    """LAIATH_* names and values the arm sets on the server."""
    if arm == "pol":
        return {ADAPT_ENV: "1"}
    if arm == "pol0":
        return {ADAPT_ENV: "1", DPAS_ENV: "0"}
    if arm_width(arm) is not None:
        return {WIDTH_ENV: str(arm_width(arm))}
    if arm_dwidth(arm) is not None:
        return {WIDTH_ENV: str(arm_dwidth(arm)), DPAS_ENV: "1"}
    return {}


def arm_allow(arm):
    return list(arm_env_vars(arm))


def server_env(base_env, arm):
    """Server environment: every LAIATH_* name outside the arm's own is dropped, then the arm's values are set."""
    env = me_client.strip_env(base_env, allow=arm_allow(arm))
    for k in (ADAPT_ENV, WIDTH_ENV, DPAS_ENV):
        env.pop(k, None)
    env.update(arm_env_vars(arm))
    return env


def cycle_order(arms, prompts, cycle):
    """(arm order, prompt order) of a 1-based cycle: both reversed for even cycles."""
    if cycle % 2 == 0:
        return list(reversed(arms)), list(reversed(prompts))
    return list(arms), list(prompts)


def init_dpas_min_m(line):
    """dpas_min_m of an init line as an int, read as a whole token (10..16 never read as 1); None when absent."""
    m = re.search(r" dpas_min_m=(\d+)(?: |$)", line)
    return int(m.group(1)) if m else None


def tier_ops(lines):
    """Ops that printed a KERNEL-TIER line with the DPAS tier."""
    ops = set()
    for l in lines:
        m = re.search(r"KERNEL-TIER op=(\w+) .*\btier=" + DPAS_TIER + r"\b", l)
        if m:
            ops.add(m.group(1))
    return ops


def declined_count(lines):
    """MG-SPEC-DECLINED lines plus MG-SPEC-DONE lines that do not carry declined=0."""
    n = sum(1 for l in lines if "MG-SPEC-DECLINED" in l)
    return n + sum(1 for l in lines if "MG-SPEC-DONE" in l and not re.search(r"\bdeclined=0(?!\d)", l))


def arm_check(arm, cycle, lines, nreq):
    """-> (ok, detail) of one boot's server log lines; nreq = requests sent (warm-up and bookend included)."""
    adapt = sum(1 for l in lines if "MG-SPEC-ADAPT " in l)
    if arm == "ar":
        spec = sum(1 for l in lines if "route=spec" in l)
        return spec == 0, f"spec_routes={spec}"
    policy = arm in ("pol", "pol0")
    w = 3 if policy else (arm_width(arm) or arm_dwidth(arm))
    want_dpas = {"pol": DPAS_POL_MIN_M, "pol0": 0}.get(arm, 1 if arm_dwidth(arm) is not None else 0)
    inits = [l for l in lines if f"MG-SPEC-INIT block=16 verify_width={w} " in l]
    init = bool(inits)
    dpas = init_dpas_min_m(inits[0]) if inits else None
    ops = tier_ops(lines)
    tiers = len(ops & set(DPAS_OPS))
    tiers_ok = set(DPAS_OPS) <= ops if want_dpas else not ops
    declined = declined_count(lines)
    ok = init and dpas == want_dpas and tiers_ok and declined == 0
    ok = ok and (adapt == nreq if policy else adapt == 0)
    detail = f"init={int(init)} dpas={'na' if dpas is None else dpas} adapt_lines={adapt}"
    if policy:
        detail += f" requests={nreq}"
    return ok, f"{detail} tiers={tiers}/{len(DPAS_OPS)} declined={declined}"


def first_diff(a, b):
    """Offset of the first differing character of two texts (the shorter length when one is a prefix), None when equal."""
    if a == b:
        return None
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


# ---- numbers --------------------------------------------------------------------------------------------------

def adapt_conf_past4(line):
    m = re.search(r"conf_past4=([0-9.]+)", line or "")
    return float(m.group(1)) if m else None


def adapt_chosen_wide(line):
    m = re.search(r"chosen_wide=(\d+)", line or "")
    return int(m.group(1)) if m else None


def mean(xs):
    return sum(xs) / len(xs)


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def rel_diff(xs):
    """Largest relative difference between values (max - min over the mean); 0 for one value."""
    return 0.0 if len(xs) < 2 else (max(xs) - min(xs)) / mean(xs)


def round_ms(tokens, tps, rounds):
    """Server round time in ms = tokens / decode tok/s / rounds."""
    return tokens / tps / rounds * 1000.0 if tps and rounds else None


def f3(x):
    return "na" if x is None else f"{x:.3f}"


def csv(xs):
    return ",".join(f"{x:.2f}" for x in xs)


# ---- request --------------------------------------------------------------------------------------------------

def proc_state(pid):
    """-> "state=<s> wchan=<w>" of a Linux process; na when unreadable."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        state = stat.rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        state = "na"
    try:
        wchan = Path(f"/proc/{pid}/wchan").read_text(encoding="utf-8").strip() or "na"
    except OSError:
        wchan = "na"
    return f"state={state} wchan={wchan}"


def one_request(srv, rid, content, *, markers=()):
    """One greedy request: -> record (or {"err"}), the server lines it produced. The record keeps the reply text and
    its degeneracy verdict (a control marker of `markers` or an n-gram loop, None when clean)."""
    body = me_client.chat_body([{"role": "user", "content": content}], request_id=rid, temperature=0,
                               max_tokens=MAX_TOKENS, extras={"engine.disable_radix": "1"})
    start = len(srv.snapshot())
    prev = socket.getdefaulttimeout()
    socket.setdefaulttimeout(REQ_TIMEOUT_S)
    try:
        status, resp = me_client.http_json(srv.base + "/v1/chat/completions", body)
    except (OSError, http.client.HTTPException) as e:
        lines = srv.snapshot()[start:]
        tmo = (TimeoutError, socket.timeout)
        if isinstance(e, tmo) or isinstance(getattr(e, "reason", None), tmo):
            return {"err": f"timeout {REQ_TIMEOUT_S:g}s {proc_state(srv.proc.pid)}"}, lines
        return {"err": f"conn {type(e).__name__}: {str(e)[:160]}"}, lines
    finally:
        socket.setdefaulttimeout(prev)
    time.sleep(0.5)
    lines = srv.snapshot()[start:]
    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
        return {"err": f"HTTP {status}: {str(resp)[:200]}"}, lines
    msg = resp["choices"][0].get("message") or {}
    text = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
    u, met = resp.get("usage") or {}, resp.get("laiath_metrics") or {}
    return {"ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"), "tps": met.get("decode_tps"),
            "md5": hashlib.md5(text.encode("utf-8")).hexdigest()[:12], "tlen": len(text), "text": text,
            "degen": me_client.degeneracy_reason(text, markers)}, lines


def rounds_of(lines):
    for l in lines:
        m = re.search(r"MG-SPEC-DONE .*?rounds=(\d+)", l)
        if m:
            return int(m.group(1))
    return None


def stop_bounded(srv):
    """Stop the server with a bound: SIGTERM, then SIGKILL after STOP_WAIT_S. -> "" or "stop=unkillable <proc state>"."""
    proc = getattr(srv, "proc", None)
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                return f"stop=unkillable {proc_state(proc.pid)}"
    srv.stop()
    return ""


def request_defect(srv, rec):
    """-> defect text of a request on a ready server (timeout, transport error, dead server), else None."""
    err = rec.get("err", "")
    rc = srv.proc.poll()
    if not (err.startswith("timeout") or err.startswith("conn") or rc is not None):
        return None
    text = err or "server-exited"
    return text + (f" exited={rc}" if rc is not None else "")


def boot_arm_real(a, arm, cycle, order, env_base, matrix, argv_base, out, pw, *, markers=()):
    """Boot the server of one arm, run warm-up + measured prompts + bookend.
    -> {"infra": reason} or {"idle_pre", "idle_post", "thermal", "recs": {id: rec}, "bookend": rec, "lines", "nreq"}."""
    machine_total = mpr.machine_total_bytes()
    pre = mpr.idle_read(a.idle_margin_bytes, a.idle_poll_s, a.idle_wait_s, None, None, machine_total)
    if not pre["ok"]:
        return {"infra": "gpu-busy" if pre["free"] >= 0 else "gpu-not-idle", "idle_pre": pre}
    argv = list(argv_base)
    if arm != "ar":
        argv += ["--dflash2-draft", a.draft]
    tag = f"{arm}-c{cycle}"
    srv = me_client.Server(a.exe, a.gguf, argv, server_env(env_base, arm), Path(out) / tag)
    res = {"idle_pre": pre, "recs": {}, "nreq": 0}
    last = "warmup"
    try:
        srv.start()
        if not srv.wait_ready():
            res["infra"] = "server-not-ready"
            return res
        if a.thermal_start_c > 0:
            _, res["thermal"] = mpr.thermal_gate(a.thermal_start_c, a.thermal_wait_s, a.thermal_poll_s, pw)
        content = dict(matrix)
        first = order[0]
        rec, _ = one_request(srv, f"{tag}-warm", content[first])
        res["nreq"] += 1
        d = request_defect(srv, rec) or rec.get("err")
        if d:
            res["defect"], res["defect_at"] = d, "warmup"
            return res
        for pid in order:
            last = pid
            rec, lines = one_request(srv, f"{tag}-{pid}", content[pid], markers=markers)
            res["nreq"] += 1
            d = request_defect(srv, rec)
            if d:
                res["defect"], res["defect_at"] = d, pid
                return res
            rec["rounds"] = rounds_of(lines)
            rec["adapt"] = [l for l in lines if "MG-SPEC-ADAPT " in l]
            res["recs"][pid] = rec
        last = "bookend"
        rec, _ = one_request(srv, f"{tag}-bookend", content[first])
        res["nreq"] += 1
        res["bookend"] = rec
        d = request_defect(srv, rec) or rec.get("err")
        if d:
            res["defect"], res["defect_at"] = d, "bookend"
            return res
    finally:
        stop = stop_bounded(srv)
        if stop:
            res["defect"] = (res["defect"] + " " + stop) if res.get("defect") else stop
            res.setdefault("defect_at", last)
        res["lines"] = [l.rstrip("\r\n") for l in srv.snapshot()]
    res["idle_post"] = mpr.idle_read(a.idle_margin_bytes, a.idle_poll_s, a.idle_wait_s, None, None, machine_total)
    return res


# ---- matrix ---------------------------------------------------------------------------------------------------

def run_matrix(arms, prompts, cycles, boot_arm, out=print):
    """Run every (cycle, arm) boot through boot_arm(arm, cycle, prompt_order) and print the SWM_* lines. -> exit code."""
    ids = list(prompts)
    tps = {}      # (prompt, arm) -> {cycle: tps}
    tlens, ptoks, conf, rounds, ctoks = {}, {}, {}, {}, {}
    arm_md5, arm_tlen, texts, degen = {}, {}, {}, {}   # (prompt, arm) -> {cycle: value}
    wide = {}
    bad = False
    boots = 0
    checks_ok = True
    for cyc in range(1, cycles + 1):
        arm_order, pr_order = cycle_order(arms, ids, cyc)
        for arm in arm_order:
            res = boot_arm(arm, cyc, pr_order)
            boots += 1
            if res.get("defect"):
                out(f"SWM_MISSING prompt={res['defect_at']} arm={arm} cycle={cyc} {res['defect']}")
                out(f"SWM_CHECKS ok=0 boots={boots}")
                return 1
            if res.get("infra"):
                out(f"INFRA {res['infra']} arm={arm} cycle={cyc}")
                if bad or not checks_ok:
                    out(f"SWM_CHECKS ok=0 boots={boots}")
                    return 1
                return EXIT_INFRA
            out(mpr.idle_line(f"SWM_IDLE pre arm={arm} cycle={cyc}", res["idle_pre"]))
            out(mpr.idle_line(f"SWM_IDLE post arm={arm} cycle={cyc}", res["idle_post"]))
            if res.get("thermal"):
                out(res["thermal"])
            if not res["idle_post"]["ok"]:
                out(f"INFRA idle-read-failed arm={arm} cycle={cyc}")
                if bad or not checks_ok:
                    out(f"SWM_CHECKS ok=0 boots={boots}")
                    return 1
                return EXIT_INFRA
            recs, lines = res["recs"], res["lines"]
            good = [p for p in pr_order if p in recs and "err" not in recs[p] and recs[p].get("tps")]
            first = recs.get(pr_order[0], {})
            bk = res.get("bookend") or {}
            if first.get("tps") and bk.get("tps"):
                ratio = bk["tps"] / first["tps"]
                out(f"SWM_TREND arm={arm} cycle={cyc} first={first['tps']:.2f} last={bk['tps']:.2f} ratio={ratio:.3f}")
                if ratio < HEATSOAK_RATIO:
                    out(f"SWM_HEATSOAK arm={arm} cycle={cyc} ratio={ratio:.3f}")
            ok, detail = arm_check(arm, cyc, lines, res["nreq"])
            checks_ok = checks_ok and ok
            out(f"SWM_ARM arm={arm} cycle={cyc} ok={int(ok)} {detail}")
            rc_ = route_counts(lines)
            out(f"SWM_ROUTE arm={arm} cycle={cyc} " + (" ".join(f"{k}={v}" for k, v in sorted(rc_.items())) or "none"))
            for p in good:
                r = recs[p]
                tps.setdefault((p, arm), {})[cyc] = r["tps"]
                arm_md5.setdefault((p, arm), {})[cyc] = r["md5"]
                arm_tlen.setdefault((p, arm), {})[cyc] = r["tlen"]
                texts.setdefault((p, arm), {})[cyc] = r.get("text")
                degen.setdefault((p, arm), {})[cyc] = r.get("degen")
                tlens.setdefault(p, []).append(r["tlen"])
                ptoks.setdefault(p, set()).add(r["ptok"])
                if r.get("rounds"):
                    rounds.setdefault((p, arm), []).append(r["rounds"])
                    ctoks.setdefault((p, arm), []).append(r.get("ctok") or MAX_TOKENS)
                if arm == "pol":
                    for l in r.get("adapt", []):
                        out(f"SWM_ECHO prompt={p} cycle={cyc} {l}")
                    cs = [adapt_conf_past4(l) for l in r.get("adapt", [])]
                    cs = [c for c in cs if c is not None]
                    if cs:
                        conf.setdefault(p, {})[cyc] = mean(cs)
                    ws = [adapt_chosen_wide(l) for l in r.get("adapt", [])]
                    ws = [w for w in ws if w is not None]
                    if ws:
                        wide.setdefault(p, {})[cyc] = sum(ws)
            for p in pr_order:
                if p not in good:
                    bad = True
                    out(f"SWM_MISSING prompt={p} arm={arm} cycle={cyc} "
                        f"{(recs.get(p) or {}).get('err', 'no-record')}")

    cyc_ids = range(1, cycles + 1)
    has_ar = "ar" in arms
    others = [a for a in arms if a != "ar"]
    exact = [a for a in arms if a == "ar" or a == "pol0" or arm_width(a) is not None]   # replies must be identical
    dgroup = [a for a in arms if arm_dwidth(a) is not None]                           # DPAS fixed widths: identical
    judged = [a for a in arms if a == "pol" or arm_dwidth(a) is not None]             # content-only replies
    complete = not bad
    point_ok = True
    drift = {}
    for p in ids:
        parts = [f"prompt={p}", f"prompt_tokens={sorted(ptoks.get(p, {0}))[0]}",
                 f"tlen={min(tlens.get(p, [0]))}"]
        full = True
        means = {}
        for a in arms:
            vals = [tps.get((p, a), {}).get(c) for c in cyc_ids]
            if any(v is None for v in vals):
                full = False
                parts.append(f"{a}_tps=" + ",".join("na" if v is None else f"{v:.2f}" for v in vals))
                continue
            means[a] = mean(vals)
            parts.append(f"{a}_tps={csv(vals)}")
        if has_ar and "ar" in means:
            for a in others:
                if a in means:
                    parts.append(f"ratio_{a}={f3(means[a] / means['ar'])}")
        arm_drifts = [rel_diff([tps[(p, a)][c] for c in cyc_ids]) for a in arms
                      if all(c in tps.get((p, a), {}) for c in cyc_ids)]
        drift[p] = max(arm_drifts) if arm_drifts else 0.0
        parts.append(f"drift={drift[p]:.3f}")
        if "pol" in arms:
            cs = list(conf.get(p, {}).values())
            parts.append(f"conf_past4={f3(mean(cs)) if cs else 'na'}")
            wc = wide.get(p, {})
            parts.append(f"chosen_wide={sum(wc.values()) if wc else 'na'}")
        ptok_eq = len(ptoks.get(p, set())) == 1 and full

        def group_eq(group):
            if not group:
                return None
            vals = {m for a in group for m in arm_md5.get((p, a), {}).values()}
            ts = [t for a in group for t in arm_tlen.get((p, a), {}).values()] or [0]
            return len(vals) == 1 and min(ts) >= MIN_TLEN and full

        def flag(x):
            return "na" if x is None else int(x)
        md5_eq, dmd5_eq = group_eq(exact), group_eq(dgroup)
        if "pol" in arms and has_ar:
            k = sum(1 for c in cyc_ids if arm_md5.get((p, "pol"), {}).get(c) is not None
                    and arm_md5[(p, "pol")][c] == arm_md5.get((p, "ar"), {}).get(c))
            pol_eq = f"{k}/{cycles}"
        else:
            pol_eq = "na"
        dpas_ok = None
        if judged:
            dpas_ok = all(arm_tlen.get((p, a), {}).get(c, 0) >= MIN_TLEN and (p, a) in degen
                          and degen[(p, a)].get(c, "absent") is None for a in judged for c in cyc_ids)
        div = []
        if has_ar:
            for a in judged:
                for c in cyc_ids:
                    ta, tr = texts.get((p, a), {}).get(c), texts.get((p, "ar"), {}).get(c)
                    if ta is not None and tr is not None:
                        div.append(first_diff(ta, tr))
        offs = [d for d in div if d is not None]
        div_ar = "na" if not div else (min(offs) if offs else "eq")
        parts.append(f"ptok_eq={int(ptok_eq)}")
        parts.append(f"md5_eq={flag(md5_eq)}")
        parts.append(f"dmd5_eq={flag(dmd5_eq)}")
        parts.append(f"pol_eq_ar={pol_eq}")
        parts.append(f"dpas_ok={flag(dpas_ok)}")
        parts.append(f"div_ar={div_ar}")
        out("SWM_POINT " + " ".join(parts))
        point_ok = point_ok and ptok_eq and md5_eq is not False and dmd5_eq is not False and dpas_ok is not False
        complete = complete and full

    if has_ar:
        for c in cyc_ids:
            fields = []
            for a in others:
                rs = [tps[(p, a)][c] / tps[(p, "ar")][c] for p in ids
                      if c in tps.get((p, a), {}) and c in tps.get((p, "ar"), {})]
                if rs:
                    fields.append(f"ratio_{a}={f3(geomean(rs))}")
            out(f"SWM_GEOMEAN cycle={c} " + " ".join(fields))
    if "pol" in arms and "w3" in arms and complete:
        t = max(statistics.median(drift.values()), DRIFT_FLOOR)
        hold = True
        for c in cyc_ids:
            gp = geomean([tps[(p, "pol")][c] for p in ids])
            g3 = geomean([tps[(p, "w3")][c] for p in ids])
            hold = hold and gp > g3 * (1 + t)
            for p in ids:
                hold = hold and tps[(p, "pol")][c] >= tps[(p, "w3")][c] * (1 - max(drift[p], DRIFT_FLOOR))
        out(f"SWM_FLIP threshold={t:.3f} drift_med={statistics.median(drift.values()):.3f} "
            f"rule={'hold' if hold else 'miss'}")
    if "pol" in arms:
        n = sum(1 for p in ids if conf.get(p) and mean(list(conf[p].values())) >= KGATE_CONF)
        out(f"SWM_KGATE prompts_ge_0.10={n}")
    if others and all(arm_width(a) is not None or arm_dwidth(a) is not None for a in others):
        m = {}
        for a in others:
            ms = []
            for p in ids:
                for c in cyc_ids:
                    rs = rounds.get((p, a), [])
                    t = tps.get((p, a), {}).get(c)
                    if t and len(rs) >= c:
                        ms.append(round_ms(ctoks[(p, a)][c - 1], t, rs[c - 1]))
            ms = [x for x in ms if x]
            if ms:
                out(f"SWM_WIDTH w={a[1:]} round_ms_mean={mean(ms):.2f}")
                m[a] = mean(ms)
        cut = SEED_STEP45_MS * STEP_CUT
        if "w4" in m and "w5" in m:
            step = m["w5"] - m["w4"]
            out(f"SWM_STEP45 ms={step:.2f} seed_ms={SEED_STEP45_MS:.2f} cut_ms={cut:.2f} below_seed={int(step < cut)}")
        if all(f"w{k}" in m for k in range(4, 9)):
            steps = [m[f"w{k}"] - m[f"w{k - 1}"] for k in range(5, 9)]
            out(f"SWM_STEPS from=4 to=8 ms={csv(steps)} cut_ms={cut:.2f} all_below={int(max(steps) < cut)}")
    ok = checks_ok and point_ok and complete
    out(f"SWM_CHECKS ok={int(ok)} boots={boots}")
    if ok:
        out(f"SWM_DONE prompts={len(ids)} cycles={cycles}")
        return 0
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--draft", help="drafter gguf (required unless the only arm is ar)")
    ap.add_argument("--manifest", default=str(me_client.REPO / "workloads/modelenable/manifests/muse_glimmer_30b.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="ar,w3,pol")
    ap.add_argument("--prompts", help="comma-separated prompt ids (default: the whole matrix)")
    ap.add_argument("--lengths", help="comma-separated prompt-token targets; adds salad-<N> prompts (seed 1) and raises "
                                      "--max-ctx / --pool-blocks when needed")
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--idle-margin-bytes", type=int, default=268435456)
    ap.add_argument("--idle-poll-s", type=float, default=1.0)
    ap.add_argument("--idle-wait-s", type=float, default=60.0)
    pw = mpr._perf_wall()
    ap.add_argument("--thermal-start-c", type=float, default=pw.THERMAL_START_C)
    ap.add_argument("--thermal-wait-s", type=float, default=pw.THERMAL_WAIT_S)
    ap.add_argument("--thermal-poll-s", type=float, default=5.0)
    a = ap.parse_args(argv)
    try:
        arms = parse_arms(a.arms)
    except ValueError as e:
        ap.error(str(e))
    if a.cycles < 1:
        ap.error("--cycles must be >= 1")
    if arms != ["ar"] and not a.draft:
        ap.error("--draft is required for any arm but ar")
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    markers = me_client.manifest_markers(manifest)
    sweep = json.loads((me_client.REPO / "workloads" / "perf-sweep" / "prompts.json").read_text(encoding="utf-8"))
    words = mpr.load_words(a.gguf, manifest)
    matrix = prompt_matrix(words, sweep)
    lengths = []
    if a.lengths:
        try:
            lengths = parse_lengths(a.lengths)
        except ValueError as e:
            ap.error(str(e))
        have = {m[0] for m in matrix}
        matrix += [m for m in length_prompts(words, lengths) if m[0] not in have]
    if a.prompts:
        want = [x for x in a.prompts.split(",") if x]
        unknown = [x for x in want if x not in dict(matrix)]
        if unknown:
            ap.error(f"unknown prompt ids {unknown}")
        matrix = [m for m in matrix if m[0] in want]
    max_ctx, pool_blocks = server_limits(lengths)
    if lengths and (max_ctx, pool_blocks) != (8192, 544):
        argv_base = set_server_flag(list(manifest["server_args"]), "--max-ctx", max_ctx)
        argv_base = set_server_flag(argv_base, "--pool-blocks", pool_blocks)
    else:
        argv_base = mpr.add_server_flag(list(manifest["server_args"]), "--max-ctx", 8192)
        argv_base = mpr.add_server_flag(argv_base, "--pool-blocks", 544)
    argv_base = mpr.add_server_flag(argv_base, "--prefill-chunk-size", 512)
    argv_base = mpr.add_server_flag(argv_base, "--max-concurrent", 1)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def boot(arm, cycle, order):
        return boot_arm_real(a, arm, cycle, order, os.environ, matrix, argv_base, out_dir, pw, markers=markers)

    print(f"SWM_CFG arms={','.join(arms)} prompts={','.join(m[0] for m in matrix)} cycles={a.cycles}", flush=True)
    return run_matrix(arms, [m[0] for m in matrix], a.cycles, boot, out=lambda s: print(s, flush=True))


if __name__ == "__main__":
    sys.exit(main())
