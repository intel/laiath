#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Roofline perf driver: decode and prefill tok/s of one laiath-api at one context, as PERF_RATIO lines
against the platform bounds in platform-derived.json (plan.md section 8.1).

One server, one unmeasured warm-up (measure mode), then N cold requests (radix off unless --radix on, a distinct
continuation prompt each, thinking off, temperature 0). Prompt fill target = max_ctx - 256 - max_tokens.
A request is valid only when its prompt, prefill, completion, rates and reply text all pass; any invalid
request fails the run. `--smoke` runs one request and never prints PERF_RATIO. No rate threshold here.

Retest (wall-simplify-plan): a request whose decode or prefill is below perf_wall.LOW_RATIO x the median of its
siblings is re-run once after an idle (same seed, radix off for that call only); the retest replaces it, one
PERF_WALL line gives the outcome (recovered | still-low) and PERF_WALL_SUMMARY v2 closes the block. Every valid
final request is graded; nothing is excluded and no run ends ungraded.

N-concurrent mode (`--concurrency N`, N > 1; plan.md C-CONC): the decode point is the aggregate tok/s of N co-batched
greedy streamed sessions (a wave), `--requests` waves, then `--prefill-requests` solo requests for the prefill point.
One clock (`time.monotonic()` in this process) stamps every SSE token event and every server log line (me_client
Server receipt times). PERF_CONC lines carry the window aggregate, cover and steps_full (a join n=N line before the
window, no join/leave inside it) of each wave.
`--steps-source spec-done` takes steps_full from the server's SPEC-DONE lines instead, for a speculative scheduler
that prints no join line: every request of the wave has one such line with batch=N, and none is received inside the
window, with a guard of at least two verify rounds.

Prefill clock (H0: acceptance at the clock of THIS run's prefill): the sampler is on by default (Linux
--freq-card auto: one KO sysfs sampler per xe card for the whole server run; afterwards the card the server process
really used, by its DRM fdinfo busy cycles, is taken; an explicit --freq-card N must be that card; an iGPU is refused
on a dGPU platform). --freq-csv (a Linux sampler CSV) and --freq-log (Windows lock_freq_checker.ps1 -UtcTimestamps
log) are external sources covering this run. The median busy clock of the measured requests' prefill windows (PL1
steady state when reached, prefill_freq.py) is compared with the platform profile clock of the bound
(platform-derived `prefill_ref_mhz`): factor = measured / ref. Sanity: busy share of the window samples > 50%, median
inside the card's [RPn, RP0]. The prefill PERF_RATIO value is normalized to the profile clock: measured x bound /
bound_at_clock, where bound_at_clock is the roofline_basis.py v3 per-chunk bound with the compute terms at the factor
(bandwidth terms unscaled; a v2/v1 basis: measured / factor). No valid clock for ANY reason (no source, no ref, read
error, no busy samples, wrong / unverified card, sanity failure) is allowed: `PERF_CLOCK_WARN prefill no-clock
reason=<r> assumed factor=0.75` (roofline_basis.NO_CLOCK_FACTOR: 25% below the reference clock) and the case is still
graded. Every PERF_CLOCK / PERF_CLOCK_WARN line carries run=<id> windows=<n> of this run.
Decode is memory-bound and never scaled. PERF_PENALTY_WARN: decode above the tier-penalized bound x 1.05 (the tier
penalty is too high for this case; informational, the run still passes).
PERF_RAW_ROOFLINE (internal trace, not a grade): measured vs the raw roofline (no-penalty roofline, bytes / BW),
raw_pct = no-penalty roofline % (measured as run, no clock normalization: the raw roofline has no clock scaling);
reports and the verdict use PERF_RATIO (penalized: the roofline %).
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import os
import random
import importlib.util
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longctx_needle  # noqa: E402
import me_client  # noqa: E402

PER_SENTENCE = longctx_needle.WORDS_PER_SENTENCE + 1  # a sentence of W words plus '.' costs W + 1 tokens
TEMPLATE_OVERHEAD = longctx_needle.TEMPLATE_OVERHEAD
FILL_RESERVE = 64  # tokens kept below the target for the chat template and the continuation instruction
# A bare "continue the words" over random filler makes the instruct model refuse and stop early (P01
# 20261125T192444Z: 85/81 tokens finish stop); asking for long prose gives the full max_tokens window.
INSTRUCTION = ("Continue this text as one long story in plain English prose, using these words. "
               "Write at least 600 words, do not stop early, and do not repeat this instruction.")
MIN_PROMPT_FRAC = 0.95
PENALTY_WARN_TOL = 0.05
PROMPT_WINDOW = 64  # prompt mode: prompt_tokens in [E, E + 64] (chat template wrapping slack)
EXIT_INFRA = 75  # validation_status.py DRIVER_INCONCLUSIVE_EXIT
METRIC_NAMES = ("decode", "prefill")
CLOCK_MIN_STEADY = 3  # fewer steady prefill windows than this: PERF_CLOCK_WARN low-n (factor still used)


def _sleep(s):
    time.sleep(s)


def _now():
    return time.monotonic()


def _mono():
    """Real monotonic clock for receipt-time comparison (tests patch _now as a fake clock, never this)."""
    return time.monotonic()


def fill_target(max_ctx, max_tokens):
    return max_ctx - TEMPLATE_OVERHEAD - max_tokens


def load_words(gguf, manifest):
    import me_2c_e2e  # lazy: pulls the gguf-backed filler sampler
    return me_2c_e2e.filler_words(gguf, manifest)


def build_prompt(words, target, seed):
    """Continuation prompt of about target - FILL_RESERVE filler tokens (never the needle question)."""
    rng = random.Random(seed)
    n_sent = max(1, (target - FILL_RESERVE) // PER_SENTENCE)
    sents = [" ".join(rng.choice(words) for _ in range(longctx_needle.WORDS_PER_SENTENCE)) + "."
             for _ in range(n_sent)]
    return " ".join(sents) + "\n\n" + INSTRUCTION


def point_bounds(platform_derived, ctx):
    """(decode_bound_tok_s, prefill_bound_tok_s) of the points entry with this ctx, as the JSON floats."""
    data = json.loads(Path(platform_derived).read_text(encoding="utf-8"))
    for p in data["points"]:
        if p["ctx"] == ctx:
            return p["decode_bound_tok_s"], p["prefill_bound_tok_s"]
    raise SystemExit(f"ME_PERF FAIL no points entry for ctx={ctx} in {platform_derived}")


def derived_extra(platform_derived, ctx):
    """(prefill_ref_mhz, {metric: raw roofline tok/s}) of a v2 basis. Raw roofline = no-penalty roofline
    (`*_bound_raw_tok_s`, legacy key `*_bound_ideal_tok_s`); None for a v1 file / missing key."""
    data = json.loads(Path(platform_derived).read_text(encoding="utf-8"))
    pt = next((p for p in data.get("points") or [] if p.get("ctx") == ctx), {})
    raw = {m: pt.get(f"{m}_bound_raw_tok_s", pt.get(f"{m}_bound_ideal_tok_s")) for m in ("decode", "prefill")}
    return data.get("prefill_ref_mhz"), raw


def chunk_check(platform_derived, run_chunk):
    """-> (ok, PERF_CHUNK line). The prefill bound carries a chunk penalty (roofline_basis.py CHUNK_ETA) computed
    at platform-derived `prefill_chunk`; a run at another chunk is not comparable and the case is invalid.
    run_chunk: the --prefill-chunk-size of this run (argument or manifest server_args), None = engine default."""
    data = json.loads(Path(platform_derived).read_text(encoding="utf-8"))
    want, src = data.get("prefill_chunk"), str(data.get("prefill_chunk_source") or "")
    if want is None:
        return True, "PERF_CHUNK unavailable reason=no-prefill_chunk-in-platform-derived"
    if run_chunk is None:
        if src == "arg":
            return False, (f"PERF_CHUNK mismatch run=engine-default target={want} source=arg "
                           f"(pass --prefill-chunk-size {want})")
        return True, f"PERF_CHUNK ok run=engine-default target={want} source={src}"
    if int(run_chunk) != int(want):
        return False, (f"PERF_CHUNK mismatch run={run_chunk} target={want} source={src} (re-derive the roofline "
                       f"with roofline_basis.py --prefill-chunk {run_chunk} or run at {want})")
    return True, f"PERF_CHUNK ok run={run_chunk} target={want} source={src}"


def _run_chunk(a, manifest):
    if a.prefill_chunk_size:
        return a.prefill_chunk_size
    args = [str(x) for x in manifest.get("server_args") or []]
    for i, x in enumerate(args):
        if x == "--prefill-chunk-size" and i + 1 < len(args):
            return int(args[i + 1])
        if x.startswith("--prefill-chunk-size="):
            return int(x.split("=", 1)[1])
    return None


def add_server_flag(argv, flag, value):
    """Append `flag value` unless argv already carries flag (`flag v` or `flag=v`): laiath-api (clap) exits 2 on a
    repeated flag. The same value is kept once; a different value is a conflict and fails the run."""
    have = None
    for i, x in enumerate(argv):
        if x == flag and i + 1 < len(argv):
            have = argv[i + 1]
        elif isinstance(x, str) and x.startswith(flag + "="):
            have = x.split("=", 1)[1]
    if have is None:
        return argv + [flag, str(value)]
    if str(have) != str(value):
        raise SystemExit(f"ME_PERF FAIL manifest server_args {flag} {have} conflicts with driver {flag} {value}")
    return argv


def _prefill_freq():
    path = me_client.REPO / ".laiath" / "scripts" / "prefill_freq.py"
    spec = importlib.util.spec_from_file_location("laiath_prefill_freq", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _roofline_basis():
    path = me_client.REPO / ".laiath" / "scripts" / "roofline_basis.py"
    spec = importlib.util.spec_from_file_location("laiath_roofline_basis", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _perf_wall():
    """STAB-3 wall contract (detect, line formats, thresholds): `.laiath/scripts/perf_wall.py`, loaded fresh per call so
    a flag override of its module constants never leaks into another run. The driver holds no copy of its rules."""
    path = me_client.REPO / ".laiath" / "scripts" / "perf_wall.py"
    spec = importlib.util.spec_from_file_location("laiath_perf_wall", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BUSY_SHARE_MIN = 0.5  # H0 sanity: > half of the samples inside the prefill windows show a non-idle clock


def start_samplers(a, out):
    """H0: sampler(s) for this run. -> (procs [(card dict, Popen, csv)], reason or None). auto = every xe card (the
    used one is picked after the run); N = that card only; off / Windows without --freq-log = none."""
    if a.freq_csv or a.freq_log:
        return [], None
    if a.freq_card == "off":
        return [], "no-clock-source:sampler-off"
    if os.name == "nt":
        return [], "no-clock-source:windows-needs-freq-log"
    pf = _prefill_freq()
    cards = pf.xe_cards()
    a._all_cards = cards
    if a.freq_card != "auto":
        cards = [c for c in cards if c["card"] == int(a.freq_card)]
        if not cards:
            return [], f"wrong-card:card{a.freq_card}-has-no-xe-freq0"
    if not cards:
        return [], "no-clock-source:no-xe-card"
    procs = []
    for c in cards:
        csv_p = out / f"prefill_freq.card{c['card']}.csv"
        procs.append((c, subprocess.Popen([sys.executable, str(me_client.REPO / ".laiath" / "scripts" /
                                                               "prefill_freq.py"), "sample", "--out", str(csv_p),
                                           "--card", str(c["card"]), "--stop-file", str(out / "prefill_freq.stop")]),
                      csv_p))
    return procs, None


def pick_card(a, procs, busy):
    """-> (card dict, csv path, reason or None): the sampled card the server process really used (busy DRM cycles)."""
    used = [(c, f) for c, _, f in procs if busy.get(c["bdf"], 0) > 0]
    if a.freq_card != "auto":
        c, _, f = procs[0]
        if not busy:
            return c, f, "card-unverified:no-drm-fdinfo-of-server"
        if not used:
            return c, f, f"wrong-card:card{c['card']}-not-used-by-server(used={','.join(sorted(busy)) or 'none'})"
    elif not used:
        return None, None, "card-unverified:server-busy-on-no-sampled-card"
    c, f = max(used, key=lambda cf: busy.get(cf[0]["bdf"], 0))
    others = getattr(a, "_all_cards", [])
    if c.get("igpu") and any(not o.get("igpu") for o in others):
        return c, f, f"wrong-card:igpu-card{c['card']}-on-dgpu-platform"
    return c, f, None


def prefill_clock(a, recs, ref_mhz, card=None, pre_reason=None, run_id="-"):
    """-> (factor, PERF_CLOCK or PERF_CLOCK_WARN line, warned). factor = steady prefill-window median MHz / ref MHz;
    any failure -> NO_CLOCK_FACTOR with a warning (never a silent factor 1)."""
    wins = [{"id": f"req{i}", "t_beg": r["t_send"], "t_end": r["t_send"] + r["prefill_ms"] / 1000.0,
             "prefill_ms": r["prefill_ms"], "prompt_tokens": r.get("prefill_tokens"),
             "prefill_tok_s": r["prefill_tps"]}
            for i, r in enumerate(recs) if r.get("valid") and r.get("t_send") and r.get("prefill_ms")]
    tag = f"windows={len(wins)} run={run_id}"
    if card:
        tag += f" card={card['card']} pci={card['bdf']}"
    nf = getattr(_roofline_basis(), "NO_CLOCK_FACTOR", 0.75)

    def warn(reason):
        return nf, (f"PERF_CLOCK_WARN prefill no-clock reason={reason} assumed factor={nf:g} ref_mhz={ref_mhz} "
                    f"{tag}"), True
    src = a.freq_log or a.freq_csv
    if pre_reason:
        return warn(pre_reason)
    if not src:
        return warn("no-clock-source")
    if not ref_mhz:
        return warn("no-prefill_ref_mhz-in-platform-derived")
    if not wins:
        return warn("no-prefill-windows")
    try:
        pf = _prefill_freq()
        fs = pf._sampler()
        rows = fs.load_windows_log(src) if a.freq_log else fs.load_csv(src)
        res = pf.summarize(rows, wins)
    except (OSError, ValueError, SystemExit) as e:
        return warn(f"clock-read-failed:{type(e).__name__}")
    st = res.get("steady") or {}
    mhz = st.get("median_mhz")
    n_all = sum(r.get("n") or 0 for r in res.get("requests") or [])
    n_busy = n_all - sum(r.get("n_idle") or 0 for r in res.get("requests") or [])
    if not mhz:
        if n_busy <= 0:
            return warn("no-busy-samples-in-prefill-windows")
        mixed = ((res.get("by_power_state") or {}).get("mixed") or {}).get("n", 0)
        return warn(f"no-steady-power-state windows_mixed={mixed} busy={n_busy}")
    share = n_busy / n_all if n_all else 0.0
    if share <= BUSY_SHARE_MIN:
        return warn(f"busy-share-{share:.2f}-not-above-{BUSY_SHARE_MIN:g}")
    lo = (card or {}).get("rpn") or 0.0
    hi = (card or {}).get("rp0") or 2.0 * float(ref_mhz)
    if not lo <= mhz <= hi:
        return warn(f"clock-{mhz}-outside-[{lo:g},{hi:g}]")
    f = mhz / float(ref_mhz)
    low_n = ""
    if (st.get("n") or 0) < CLOCK_MIN_STEADY:  # not the `PERF_CLOCK_WARN prefill` prefix: that one means no clock
        low_n = f"PERF_CLOCK_WARN low-n prefill-n={st.get('n') or 0} min={CLOCK_MIN_STEADY}\n"
    return f, (low_n + f"PERF_CLOCK prefill median_mhz={mhz} ref_mhz={ref_mhz} factor={f:.4f} "
               f"power_state={st.get('power_state')} n={st.get('n')} busy_share={share:.2f} {tag} "
               f"source={'windows' if a.freq_log else 'linux'}"), False


def bound_at_clock(platform_derived, ctx, factor, base):
    """Prefill bound with the compute terms at the clock factor (roofline_basis.py v3); None for an older basis
    (flat compute bound: the bound scales with the factor)."""
    data = json.loads(Path(platform_derived).read_text(encoding="utf-8"))
    info = data.get("prefill_model_info")
    if not info or data.get("prefill_model") != "v3-chunked":
        return None
    rb = _roofline_basis()
    return rb.prefill_bound(info, int(ctx), int(data["prefill_chunk"]), float(data["xmx_tflops"]),
                            float(data["bandwidth_gbps"]), factor, int(data.get("cards") or 1),
                            data.get("prefill_link_gbps"), data.get("xmx_int8_tflops"))["bound"]


def _pos_finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def judge(resp, target, max_tokens, markers, window=None):
    """Record of one 200 response: rates, token counts, text, validity and the first invalid reason."""
    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    usage = resp.get("usage") or {}
    met = resp.get("laiath_metrics") or {}
    ptok, ctok = usage.get("prompt_tokens"), usage.get("completion_tokens")
    actual, pre_ms, dec_tps = met.get("actual_prefill_tokens"), met.get("prefill_ms"), met.get("decode_tps")
    pre_tps = actual / (pre_ms / 1000.0) if isinstance(actual, (int, float)) and _pos_finite(pre_ms) else float("nan")
    fin = choice.get("finish_reason")
    reason = None
    lo, hi = window if window else (MIN_PROMPT_FRAC * target, target)
    if not isinstance(ptok, int) or not (lo <= ptok <= hi):
        reason = f"prompt_tokens {ptok} outside [{lo:.0f}, {hi}]"
    elif not isinstance(actual, (int, float)) or actual < MIN_PROMPT_FRAC * ptok:
        reason = f"prefill_tokens {actual} < 95% of prompt_tokens {ptok} (radix hit)"
    elif ctok != max_tokens or fin != "length":
        reason = f"completion_tokens {ctok} finish_reason {fin} (need {max_tokens} length)"
    elif not (_pos_finite(pre_tps) and _pos_finite(dec_tps)):
        reason = f"non-finite rate prefill_tps={pre_tps} decode_tps={dec_tps}"
    elif not text.strip():
        reason = "empty reply text"
    else:
        reason = me_client.degeneracy_reason(text, markers)
    return {"valid": reason is None, "reason": reason, "prefill_tps": pre_tps,
            "decode_tps": dec_tps if isinstance(dec_tps, (int, float)) else float("nan"),
            "prompt_tokens": ptok, "completion_tokens": ctok, "finish_reason": fin, "prefill_tokens": actual,
            "prefill_ms": pre_ms if _pos_finite(pre_ms) else None, "text": text, "markers": len(me_client.scan_markers(text, markers)),
            "loop": 1 if me_client.ngram_loop(text) else 0, "features": met.get("features") or {}}


def mtp_line(recs):
    """`PERF_MTP drafted=<d> accepted=<a> accept_rate=<r>` summed over the records, `PERF_MTP none` when absent."""
    d = n = 0
    seen = False
    for r in recs:
        f = r.get("features") or {}
        if isinstance(f.get("m5_mtp_drafted"), (int, float)):
            seen = True
            d += f["m5_mtp_drafted"]
            n += f.get("m5_mtp_accepted") or 0
    if not seen:
        return "PERF_MTP none"
    return f"PERF_MTP drafted={d} accepted={n} accept_rate={n / d if d else 0.0}"


def spec_accept(platform_derived, recs):
    """(scale, PERF_ACCEPT line) for a speculative basis (spec_width > 1): the decode bound is accept_len tokens per
    round over the round time, so it is rescaled by the run's measured tokens per round over the basis accept_len.
    Measured = sum(m5_mtp_accepted + m5_cycles) / sum(m5_cycles) over the valid records (cycles = rounds; each round
    emits its accepted drafts + 1). No cycles reported: scale 1, source=basis. AR basis: (1.0, None)."""
    data = json.loads(Path(platform_derived).read_text(encoding="utf-8"))
    width = data.get("spec_width") or 1
    if width <= 1:
        return 1.0, None
    a_basis = float(data.get("accept_len") or width)
    acc = cyc = 0
    for r in recs:
        f = r.get("features") or {}
        c = f.get("m5_cycles") or 0
        if isinstance(c, (int, float)) and c > 0:
            cyc += c
            acc += f.get("m5_mtp_accepted") or 0
    if not cyc:
        return 1.0, f"PERF_ACCEPT source=basis accept_len={a_basis} width={width} (no m5_cycles in the run)"
    a_run = (acc + cyc) / cyc
    return a_run / a_basis, (f"PERF_ACCEPT source=run accept_len={a_run:.4f} basis_accept_len={a_basis} "
                             f"width={width} rounds={cyc} scale={a_run / a_basis:.4f}")


def failed_record(reason, text=""):
    nan = float("nan")
    return {"valid": False, "reason": reason, "prefill_tps": nan, "decode_tps": nan, "prompt_tokens": None,
            "completion_tokens": None, "finish_reason": None, "prefill_tokens": None, "text": text,
            "markers": 0, "loop": 0, "features": {}}


def request(base, words, target, max_tokens, seed, markers, pk=None, thinking="off", slack=0, rid=None, radix="off"):
    """pk (prompt mode) = {"content": str, "window": (lo, hi)}: the content is sent verbatim for every request.
    thinking "off" sends thinking=false, "default" omits the key; slack widens the fill-mode window to target + slack.
    rid = request id (default perf<seed>). radix "on" sends no engine.disable_radix extra (and no extras key)."""
    content = pk["content"] if pk else build_prompt(words, target, seed)
    kw = {"thinking": False} if thinking == "off" else {}
    if radix != "on":
        kw["extras"] = {"engine.disable_radix": "1"}
    body = me_client.chat_body([{"role": "user", "content": content}],
                               request_id=rid or f"perf{seed}", temperature=0, max_tokens=max_tokens, **kw)
    status, resp = me_client.http_json(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict):
        return failed_record(f"HTTP {status}: {str(resp)[:300]}")
    window = pk["window"] if pk else ((MIN_PROMPT_FRAC * target, target + slack) if slack else None)
    return judge(resp, target, max_tokens, markers, window)


def spread(vals):
    med = statistics.median(vals)
    return (max(vals) - min(vals)) / med if med else float("nan")


def trimmed_spread(vals):
    """spread of vals without one min and one max; None below 4 values."""
    if len(vals) < 4:
        return None
    return spread(sorted(vals)[1:-1])


def cpu_temp():
    """-> (CPU package temperature in C or None, sensor label or no-sensor reason). Sensor pick = freq_sampler.py
    temp_source (coretemp hwmon, else x86_pkg_temp / TCPU zone); never raises."""
    if os.name == "nt":
        return None, "no-sensor:windows"
    try:
        src = _prefill_freq()._sampler().temp_source()
        if not src.get("path"):
            return None, str(src.get("reason") or "no-sensor").replace(" ", "-")
        return int(Path(src["path"]).read_text().strip()) / 1000.0, str(src["label"])
    except (OSError, ValueError, SystemExit, AttributeError):
        return None, "no-sensor:read-failed"


def temp_str(t):
    return "na" if t is None else f"{t:.1f}"


NO_SENSORS = {"gpu_reasons": None, "cpu_temp": None, "cpu_crit_c": None, "cpu_throttle": None, "pl1_tau_s": None,
              "reason": "-"}


def thermal_gate(start_c, wait_s, poll_s, pw):
    """O3 start gate: poll cpu_temp until <= start_c, or until it has not fallen by pw.THERMAL_PLATEAU_C over
    pw.THERMAL_PLATEAU_S (plateau), at most wait_s (warm). Never INFRA. -> (state, line): ok | plateau | na | warm."""
    t0 = _now()
    hist = []
    while True:
        t, label = cpu_temp()
        if t is None:
            return "na", f"PERF_THERMAL start_c=na reason={label} limit_c={start_c:g}"
        now = _now()
        waited = now - t0
        base = f"PERF_THERMAL start_c={t:.1f} limit_c={start_c:g} waited_s={waited:.1f} sensor={label}"
        if t <= start_c:
            return "ok", base
        hist.append((now, t))
        old = [h for h in hist if h[0] <= now - pw.THERMAL_PLATEAU_S]
        if old and old[-1][1] - t < pw.THERMAL_PLATEAU_C:
            return "plateau", base + " state=plateau"
        if waited >= wait_s:
            return "warm", f"PERF_COOL v={pw.WALL_V} req=0 start_c={t:.1f} waited_s={waited:g} idle_s=0 state=warm"
        _sleep(poll_s)


def idle_gap(req, last_end, min_s, pw):
    """O4: before a measured request wait until the idle gap since the last load is >= min_s. -> PERF_COOL line."""
    t0 = _now()
    idle = t0 - last_end
    if idle < min_s:
        _sleep(min_s - idle)
    now = _now()
    return pw.cool_line(req, None, now - t0, now - last_end)


def wall_window(a, samplers, t0, t1):
    """-> (sampler rows of [t0, t1], rp0 MHz or None): the sampled card with the highest clock in the window (the
    used card is only known after the run), or the external --freq-csv / --freq-log. Unreadable source -> ([], None)."""
    try:
        fs = _prefill_freq()._sampler()
        if a.freq_log:
            srcs = [(fs.load_windows_log(a.freq_log), None)]
        elif a.freq_csv:
            srcs = [(fs.load_csv(a.freq_csv), None)]
        else:
            srcs = [(fs.load_csv(str(csv_p)), c.get("rp0")) for c, _, csv_p in samplers]
    except (OSError, ValueError, KeyError, SystemExit):
        return [], None
    best = [([r for r in rows if t0 <= r["t"] <= t1], rp0) for rows, rp0 in srcs]
    best = [b for b in best if b[0]]
    if not best:
        return [], None
    return max(best, key=lambda b: sum(r.get("mhz") or 0 for r in b[0]))


def wall_check(a, pw, crit_c, rec, req, samplers, t_end):
    """Classify the request window (W3) and store the label `wall` on the record (no exclusion). -> the classify dict."""
    rows, rp0 = wall_window(a, samplers, rec["t_send"], t_end)
    res = pw.classify(rows, {"rp0_mhz": rp0, "cpu_crit_c": crit_c})
    rec["wall"] = res
    return res


def wall_retest_line(pw, req, res, first, sib, retest, outcome, metric=None):
    """PERF_WALL line of one retest: the first window's fired rule when there is one, else kind=low rule=sib."""
    if res["rules"]:
        rule = res["rules"][0]
        value, limit = res["values"][rule]
        return pw.wall_line(req, res["wall"], rule, value, limit, first, retest, outcome, metric)
    return pw.wall_line(req, "low", "sib", first, pw.LOW_RATIO * sib, first, retest, outcome, metric)


def wall_summary(pw, a, recs, retested, sens, samplers):
    """PERF_WALL_SUMMARY (v2) over the final records: state retested when a request was retested, else clean;
    sensors none when no rule was evaluable in any window, ok when every rule was, else partial."""
    na = {r for rec in recs for r in rec["wall"]["na"]}  # na in at least one window
    ids = [rid for rid, *_ in pw.RULES]
    all_na = set(ids).intersection(*(set(rec["wall"]["na"]) for rec in recs))  # na in every window
    state_s = "none" if len(all_na) == len(ids) else ("ok" if not na else "partial")
    if sens.get("reason") == "non-linux":
        reason = "non-linux"
    elif not samplers and not (a.freq_csv or a.freq_log):
        reason = "no-sampler"
    else:
        reason = "-"
    rec_n = sum(1 for o in retested.values() if o == pw.OUT_RECOVERED)
    still = [i for i, o in retested.items() if o == pw.OUT_STILL_LOW]   # power/thermal = still-low requests only
    power = sum(1 for i in still if "power" in recs[i]["wall"]["wall"])
    thermal = sum(1 for i in still if "thermal" in recs[i]["wall"]["wall"])
    return pw.summary_line("retested" if retested else "clean", len(retested), rec_n, len(retested) - rec_n,
                           power, thermal, len(recs), state_s, [i for i in ids if i in na], reason)


def machine_total_bytes():
    """Physical memory of the machine in bytes (Linux /proc/meminfo MemTotal, Windows GlobalMemoryStatusEx), else None."""
    try:
        if os.name == "nt":
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MemStatus()
            st.dwLength = ctypes.sizeof(MemStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return int(st.ullTotalPhys) or None
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError, IndexError):
        return None
    return None


def host_reclaimable_bytes(path="/proc/meminfo"):
    """Linux MemAvailable - MemFree in bytes (page cache the kernel gives back on demand), else None.

    Sysman reports MemFree as the free system memory of an integrated GPU, so a warm page cache (a GGUF read by the
    last run) reads as a busy GPU. Memory another tenant holds (anon, shmem, GPU buffers) is not in MemAvailable."""
    try:
        vals = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                key = line.split(":", 1)[0]
                if key in ("MemFree", "MemAvailable"):
                    vals[key] = int(line.split()[1]) * 1024
        return max(0, vals["MemAvailable"] - vals["MemFree"])
    except (OSError, ValueError, KeyError, IndexError):
        return None


# ---- --tenant-max-share: other DRM clients' / CPU busy share per measured request window (plan.md 24 C-TENANT) ----
def _procfs_ok():
    return Path("/proc/stat").is_file()


def _cpu_snap():
    """/proc/stat user+nice and first-8-field total, plus per pid utime / ppid / comm (clock ticks)."""
    with open("/proc/stat", encoding="utf-8") as f:
        fields = [int(x) for x in f.readline().split()[1:9]]
    pids = {}
    for pd in Path("/proc").iterdir():
        if not pd.name.isdigit():
            continue
        try:
            txt = (pd / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lp, rp = txt.find("("), txt.rfind(")")
        rest = txt[rp + 1:].split()
        if lp < 0 or rp < 0 or len(rest) < 12:
            continue
        pids[int(pd.name)] = {"utime": int(rest[11]), "ppid": int(rest[1]), "comm": txt[lp + 1:rp]}
    return {"user": fields[0] + fields[1], "total": sum(fields), "pids": pids}


def _tenant_snapper(a, srv, tenant):
    """-> snap(phase, idx=None), phase start|end|commit; a no-op without --tenant-max-share (no _drm_cycles call).
    start/end keep the latest snapshot; commit appends the pair as one request window, or with idx replaces the
    window of request idx (a retest replaces its first window)."""
    if a.tenant_max_share is None:
        return lambda phase, idx=None: None
    tenant["pid"] = getattr(getattr(srv, "proc", None), "pid", 0) or 0
    if not _procfs_ok():
        tenant["reason"] = "no-procfs"
        return lambda phase, idx=None: None
    drm = _prefill_freq()._drm_cycles

    def snap(phase, idx=None):
        if tenant["reason"]:
            return
        if phase == "commit":
            for off, key in enumerate(("start", "end")):
                s, c, t = tenant.pop(key)
                if idx is None:
                    tenant["snaps"].append(s)
                    tenant["cpus"].append(c)
                    tenant["times"].append(t)
                else:
                    tenant["snaps"][2 * idx + off] = s
                    tenant["cpus"][2 * idx + off] = c
                    tenant["times"][2 * idx + off] = t
            return
        try:
            tenant[phase] = (drm(), _cpu_snap(), time.monotonic())
        except OSError:
            tenant["reason"] = "procfs-error"
    return snap


def tenant_result(limit, tenant):
    if tenant["reason"]:
        return "unavailable", f"PERF_TENANT unavailable reason={tenant['reason']} limit={limit:g}"
    return tenant_verdict(tenant["snaps"], tenant["cpus"], tenant["times"], tenant["pid"],
                          {os.getpid()}, limit, paired=True)


def oc_pid_set(pid_same, c1):
    """Pids whose DRM clients are all on another card and whose comm is the other box's perf server (laiath-api);
    one definition for tenant_verdict."""
    return {p for p, same in pid_same.items() if not same and c1["pids"].get(p, {}).get("comm") == "laiath-api"}


def tenant_verdict(snaps, cpus, times, server_pid, exclude, limit, paired=False):
    """-> (state, line), state in ok|busy|unavailable. snaps: _drm_cycles() list, cpus: _cpu_snap() list, times:
    time.monotonic() list, one entry per snapshot; window i = snapshot i to i + 1, or with paired=True
    (the driver: start/end around one request) snapshot 2i to 2i + 1."""
    lim = f"{limit:g}"
    n = len(snaps) // 2 if paired else len(snaps) - 1
    excl = set(exclude) | {server_pid}

    def unavailable(reason):
        return "unavailable", f"PERF_TENANT unavailable reason={reason} limit={lim}"

    best = (0.0, -1, 0, "-", "-")  # share, window, pid, comm, engine
    clients, cpu_other, other, oc_cpu = set(), 0.0, set(), 0.0
    for i in range(n):
        w0 = 2 * i if paired else i
        w1 = w0 + 1
        s0, s1 = snaps[w0], snaps[w1]
        srv = [k for k in s1 if k[0] == server_pid and k in s0]
        if not srv:
            return unavailable("no-server-client")
        wall_ns = (times[w1] - times[w0]) * 1e9
        den = {}
        for k in srv:
            for e, t1 in s1[k]["total"].items():
                den[e] = max(den.get(e, 0), t1 - s0[k]["total"].get(e, t1))
        den_ns = wall_ns if wall_ns > 0 and any(s1[k]["engine_ns"] for k in srv) else 0.0
        if not any(d > 0 for d in den.values()) and den_ns <= 0:
            return unavailable("no-denominator")
        srv_pdev = {s1[k].get("pdev") for k in srv} - {None}
        pid_same = {}  # pid -> True when it has a same-card or unknown-pdev client
        for k, v1 in s1.items():
            if k[0] in excl:
                continue
            pd = v1.get("pdev")
            if srv_pdev and pd is not None and pd not in srv_pdev:
                other.add(k)
                pid_same.setdefault(k[0], False)
                continue
            pid_same[k[0]] = True
            clients.add(k)
            v0 = s0.get(k) or {"busy": {}, "engine_ns": {}}  # a key absent from snapshot i started at 0
            deltas = [(e, b1 - v0["busy"].get(e, 0), den.get(e, 0)) for e, b1 in v1["busy"].items()]
            deltas += [(e, n1 - v0["engine_ns"].get(e, 0), den_ns) for e, n1 in v1["engine_ns"].items()]
            for e, db, dn in deltas:
                if db <= 0:
                    continue
                if dn <= 0:
                    return unavailable("no-denominator")
                if db / dn > best[0]:
                    best = (db / dn, i, k[0], v1["comm"], e)
        c0, c1 = cpus[w0], cpus[w1]
        dtot = c1["total"] - c0["total"]
        if dtot <= 0:
            return unavailable("no-denominator")
        skip = set(excl) | {p for p, v in c1["pids"].items() if v["ppid"] in excl}
        oc_pids = oc_pid_set(pid_same, c1)
        oc_skip = set()
        if oc_pids:
            oc_skip = oc_pids | {p for p, v in c1["pids"].items() if v["ppid"] in oc_pids}
            oc_skip |= {pp for pp in (c1["pids"][p]["ppid"] for p in oc_pids if p in c1["pids"])
                        if pid_same.get(pp) is not True}
            skip |= oc_skip
        d_excl, d_oc, top = 0, 0, (0, 0, "-")
        for p, v in c1["pids"].items():
            du = v["utime"] - c0["pids"].get(p, {"utime": 0})["utime"]
            if p in skip:
                d_excl += du
                if p in oc_skip and p not in excl:
                    d_oc += du
            elif du > top[0]:
                top = (du, p, v["comm"])
        oc_cpu = max(oc_cpu, max(0, d_oc) / dtot)
        share = max(0, (c1["user"] - c0["user"]) - d_excl) / dtot
        cpu_other = max(cpu_other, share)
        if share > best[0]:
            best = (share, i, top[1], top[2], "cpu")
    if n < 1:
        return unavailable("no-denominator")
    head = f"max_share={best[0]:.3f} limit={lim} windows={n}"
    if best[0] >= limit:
        return "busy", f"PERF_TENANT busy {head} req={best[1]} pid={best[2]} comm={best[3]} engine={best[4]}"
    tail = f" other_card={len(other)} other_card_cpu={oc_cpu:.3f}" if other else ""
    return "ok", f"PERF_TENANT ok {head} clients={len(clients)} cpu_other={cpu_other:.3f}{tail}"


def print_weights(srv):
    for line in srv.snapshot():
        if line.startswith("[weights]"):
            print(line, flush=True)


def print_kv_pool(srv):
    for line in srv.snapshot():
        if line.startswith("[kv_pool]"):
            print(line.rstrip("\r\n"), flush=True)


def boot_once(a, words, target, max_tokens, markers, argv_extra, env, out_dir, phase, pk=None):
    """One extra server boot sending the smoke request 0 again: (ready, record or None, snapshot)."""
    srv = me_client.Server(a.exe, a.gguf, argv_extra, env, out_dir, phase=phase)
    rec = None
    try:
        srv.start()
        ready = srv.wait_ready()
        if ready:
            rec = request(srv.base, words, target, max_tokens, 1, markers, pk, a.thinking, a.prompt_slack)
    finally:
        srv.stop()
    return ready, rec, [l.rstrip("\r\n") for l in srv.snapshot()]


def ab_boots(a, words, target, max_tokens, markers, argv_extra, env, out, main_rec, pk=None):
    """Same-commit env A/B: boot with NAME=VAL (added after strip_env), compare reply texts; a third boot at
    the main env only on a mismatch (debug aid, never changes the verdict)."""
    name, _, val = a.ab_env.partition("=")
    env2 = dict(env)
    env2[name] = val
    ready, rec, snap = boot_once(a, words, target, max_tokens, markers, argv_extra, env2, out / "ab",
                                 "server-ready-ab", pk)
    res = {"snap": snap, "reason": None, "equal": False, "r2r": None, "texts": {}}
    if not ready:
        res["reason"] = "not-ready"
        return res
    if not rec["valid"]:
        res["reason"] = "invalid"
        return res
    res["equal"] = rec["text"] == main_rec["text"]
    if not res["equal"]:
        res["texts"]["ab"] = rec["text"]
        r_ready, r_rec, _ = boot_once(a, words, target, max_tokens, markers, argv_extra, env, out / "r2r",
                                      "server-ready-r2r", pk)
        if r_ready and r_rec is not None:
            res["r2r"] = r_rec["text"] == main_rec["text"]
            res["texts"]["r2r"] = r_rec["text"]
        else:
            res["r2r"] = False
    return res


def radix_count(main_snap, expect, retested=0):
    """C-RADIX-COUNT: (PERF_RADIX_COUNT line, ok) over the main server log lines.
    capture_ok counts cold requests with >= 1 stored capture (one engine line per ladder rung).
    retested = requests re-run with radix disabled (O1): the engine logs exactly that many `reason=disabled` routes."""
    def cnt(*prefixes):
        return sum(1 for l in main_snap if l.startswith(prefixes))
    cold_prefixes = ("INKLING2-RADIX route=cold reason=no_match ", "INKLING2-RADIX route=cold reason=no_snapshot ")
    cap = 0
    seg_cold = False   # current segment (opened by a route line) is cold
    seg_done = False   # current segment already counted
    for l in main_snap:
        if l.startswith("INKLING2-RADIX route="):
            seg_cold = l.startswith(cold_prefixes)
            seg_done = False
        elif (seg_cold and not seg_done and l.startswith("INKLING2-RADIX-CAPTURE ")
              and " stored=1 reason=ok" in l):
            cap += 1
            seg_done = True
    cold = cnt(*cold_prefixes)
    hit = cnt("INKLING2-RADIX route=hit ")
    dis = cnt("INKLING2-RADIX route=cold reason=disabled ")
    ok = cap == expect and cold == expect and hit == 0 and dis == retested
    return (f"PERF_RADIX_COUNT capture_ok={cap} cold={cold} hit={hit} disabled={dis} expect={expect} "
            f"verdict={'ok' if ok else 'FAIL'}"), ok


RADIX_DISABLED_ROUTE = "INKLING2-RADIX route=cold reason=disabled"


def check_lines(a, main_snap, good, ab, retested=0):
    """Print the arm, floor, ab-expect, ab, ab-r2r lines; True when every check printed ok.
    retested = requests the retest pass re-ran with radix off (O1): their `reason=disabled` routes (at most that
    many) are the driver's own opt-out, not an arm fallback, as in radix_count."""
    ok = True
    for spec in a.arm_check:
        used, _, fb = spec.partition("|")
        used_seen = sum(1 for l in main_snap if l.startswith(used))
        fb_lines = [l for l in main_snap if fb and l.startswith(fb)]
        fb_seen = len(fb_lines)
        excused = min(retested, sum(1 for l in fb_lines if l.startswith(RADIX_DISABLED_ROUTE)))
        if used_seen >= 1 and fb_seen - excused == 0:
            print(f"PERF_ARM ok used={used}", flush=True)
        else:
            ok = False
            print(f"PERF_ARM FAIL used={used} used_seen={used_seen} fallback_seen={fb_seen}"
                  + (f" retest_excused={excused}" if excused else ""), flush=True)
    if a.prefill_floor is not None:
        vals = [r["prefill_tps"] for r in good]
        med = statistics.median(vals) if vals else float("nan")
        up = med >= float(a.prefill_floor)
        ok = ok and up
        print(f"PERF_FLOOR prefill median={med:.1f} floor={a.prefill_floor} {'ok' if up else 'below'}", flush=True)
    if ab is None:
        return ok
    for prefix in a.ab_expect:
        hit = any(l.startswith(prefix) for l in ab["snap"])
        ok = ok and hit
        print(f"PERF_AB_EXPECT {'ok' if hit else 'FAIL'} prefix={prefix}", flush=True)
    tail = f" reason={ab['reason']}" if ab["reason"] else ""
    print(f"PERF_AB env={a.ab_env} equal={str(ab['equal']).lower()}{tail}", flush=True)
    ok = ok and ab["equal"]
    if ab["r2r"] is not None:
        print(f"PERF_AB_R2R equal={str(ab['r2r']).lower()}", flush=True)
    for boot in ("ab", "r2r"):
        if boot in ab["texts"]:
            print(f"PERF_AB_REPLY boot={boot} text={json.dumps(ab['texts'][boot])}", flush=True)
    return ok


def basis_fields(platform_derived, ctx):
    """(weight_bytes, kv_bytes, profile_sha) of platform-derived.json at this ctx; 'missing' for an absent key."""
    data = json.loads(Path(platform_derived).read_text(encoding="utf-8"))
    pt = next((p for p in data["points"] if p["ctx"] == ctx), {})
    wb, kv = data.get("weight_bytes"), pt.get("kv_bytes")
    return (int(wb) if wb is not None else "missing", int(kv) if kv is not None else "missing",
            data.get("profile_sha", "missing"))


def gpu_probe():
    """(free, size, loc, name, integrated, reclaim) of the one device gpu_free_mem.py --hw reports, else None (exit != 0,
    zero or several MEM lines, or a MEM-ERR line is an unreadable reading). name is `unknown` when no HW name line.
    reclaim: host_reclaimable_bytes() for loc=system (None for loc=device or when unreadable)."""
    try:
        p = subprocess.run([sys.executable, str(me_client.REPO / ".laiath" / "scripts" / "gpu_free_mem.py"), "--hw"],
                           capture_output=True, text=True)
    except OSError:
        return None
    lines = p.stdout.splitlines()
    mem = me_client.selected_mem_line(p.returncode, p.stdout)
    if mem is None:
        return None
    m = re.search(r"\bloc=(\S+) free=(\d+) size=(\d+)", mem)
    if not m:
        return None
    sel = mem.split()[1]
    pre = f"HW {sel} name "
    name = next((l[len(pre):].strip() for l in lines if l.startswith(pre)), "unknown")
    integrated = f"HW {sel} integrated 1" in [l.strip() for l in lines]
    reclaim = host_reclaimable_bytes() if m.group(1) == "system" else None
    return int(m.group(2)), int(m.group(3)), m.group(1), name, integrated, reclaim


def own_memory(loc, integrated=False):
    """The memory is the device's own: dedicated, or system memory of an integrated GPU (machine_facts.py:638)."""
    return loc == "device" or (loc == "system" and bool(integrated))


IDLE_FLOOR_FRAC = 0.6  # integrated GPU: free system memory floor as a share of the machine total


def idle_floor(min_free, loc, machine_total):
    """--idle-min-free-bytes; None = 0.6 x machine total for loc=system, else 0."""
    if min_free is not None:
        return min_free
    return IDLE_FLOOR_FRAC * machine_total if loc == "system" and machine_total else 0


def idle_ok(free, size, loc, margin, integrated=False, want_loc=None, floor=0):
    """want_loc (--idle-loc), when given, must equal loc; otherwise own_memory decides. floor: free must reach it."""
    loc_ok = loc == want_loc if want_loc else own_memory(loc, integrated)
    return free >= 0 and loc_ok and free >= size - margin and free >= floor


def idle_read(margin, poll_s, wait_s, want_loc=None, min_free=None, machine_total=None):
    """Poll gpu_probe until idle_ok or wait_s seconds since the first read: dict of the printed read."""
    t0, name = _now(), "unknown"
    while True:
        r = gpu_probe()
        free, size, loc = (-1, -1, "unknown") if r is None else r[:3]
        integrated = False if r is None or len(r) < 5 else bool(r[4])
        reclaim = r[5] if r is not None and len(r) >= 6 and loc == "system" else None
        if r is not None:
            name = r[3]
        floor = idle_floor(min_free, loc, machine_total)
        avail = free + reclaim if reclaim and free >= 0 else free  # page cache is not memory a tenant holds
        ok = idle_ok(avail, size, loc, margin, integrated, want_loc, floor)
        waited = _now() - t0
        if ok or waited >= wait_s:
            return {"free": free, "size": size, "loc": loc, "name": name, "wait": waited, "ok": ok,
                    "integrated": integrated, "floor": floor, "machine_total": machine_total,
                    "reclaim": reclaim, "avail": avail}
        _sleep(poll_s)


def idle_line(tag, r):
    mt = r.get("machine_total")
    tail = f" reclaim={r['reclaim']}" if r.get("reclaim") is not None else ""
    return (f"{tag} free={r['free']} total={r['size']} loc={r['loc']} wait_s={r['wait']:.1f} "
            f"ok={1 if r['ok'] else 0} machine_total={mt if mt else 'unknown'}{tail}")


def host_pci():
    """PCI addresses of the visible /dev/dri/renderD* nodes by device number (st_rdev), else `unknown`."""
    try:
        bdfs = []
        for node in sorted(glob.glob("/dev/dri/renderD*")):
            r = os.stat(node).st_rdev
            bdfs.append(os.path.basename(os.path.realpath("/sys/dev/char/%d:%d/device" % (os.major(r), os.minor(r)))))
    except (OSError, AttributeError):
        return "unknown"
    return ",".join(sorted(bdfs)) or "unknown"


# ---- N-concurrent mode (plan.md C-CONC, 17.1) ----
COVER_MIN = 0.5            # plan choice: a wave whose window covers < half of the median decode span is invalid
LOW_WAVE_RATIO = 0.9       # RT-9: a wave is low below this x the median agg of the other waves
JOIN_PREFIX = "INKLING2-BATCH join "     # laiath-engine state.rs:3750 (emit at :9146)
LEAVE_PREFIX = "INKLING2-BATCH leave "   # state.rs:3745
RADIX_COLD_PREFIXES = ("INKLING2-RADIX route=cold reason=no_match ", "INKLING2-RADIX route=cold reason=no_snapshot ")


def stream_request(url, body):
    """Streamed chat completion (the me_concurrent_eq.py _stream pattern) -> (status, resp, events). resp is a
    non-stream-shaped dict for judge(); events = time.monotonic() of every chunk with non-empty content or
    reasoning_content."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=me_client._HEADERS)
    text, reasoning, finish, usage, met, events = [], [], None, None, None, []
    try:
        with me_client._opener().open(req, timeout=900) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                j = json.loads(payload)
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("laiath_metrics"):
                    met = j["laiath_metrics"]
                ch = (j.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    text.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                if delta.get("content") or delta.get("reasoning_content"):
                    events.append(_mono())
                finish = ch.get("finish_reason") or finish
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:300], []
    resp = {"choices": [{"message": {"content": "".join(text), "reasoning_content": "".join(reasoning)},
                         "finish_reason": finish}], "usage": usage or {}, "laiath_metrics": met or {}}
    return 200, resp, events


def event_gap_bound(reasoning, content):
    """C-EVGAP (plan.md 17.5) -> (shape, lo, hi): the allowed `completion_tokens - events` gap of a streamed reply.
    Source: laiath-api engine.rs `Inkling2Split` (marker strings, `feed`, `answer_part`, `finish`): the split drops its
    marker tokens (single token ids, gguf-analysis.md:171-172) from the SSE while usage counts them.
    R only -> (R, 1, 1); R and C -> (RC, 3, 4); C only -> (C, 0, 1); neither -> (none, None, None), no gap check."""
    if reasoning and content:
        return "RC", 3, 4
    if reasoning:
        return "R", 1, 1
    if content:
        return "C", 0, 1
    return "none", None, None


def wave_request(base, words, target, max_tokens, seed, markers, thinking, slack, rid, radix):
    """One streamed request of a wave -> judge() record plus `events`; a completion_tokens - events gap outside the
    event_gap_bound range makes it invalid."""
    kw = {"thinking": False} if thinking == "off" else {}
    if radix != "on":
        kw["extras"] = {"engine.disable_radix": "1"}
    body = me_client.chat_body([{"role": "user", "content": build_prompt(words, target, seed)}],
                               request_id=rid, temperature=0, max_tokens=max_tokens, **kw)
    status, resp, events = stream_request(base + "/v1/chat/completions", body)
    if status != 200 or not isinstance(resp, dict):
        rec = failed_record(f"HTTP {status}: {str(resp)[:300]}")
        rec["events"] = []
        return rec
    rec = judge(resp, target, max_tokens, markers, (MIN_PROMPT_FRAC * target, target + slack) if slack else None)
    rec["events"] = events
    msg = resp["choices"][0].get("message") or {}
    reasoning, content = msg.get("reasoning_content") or "", msg.get("content") or ""
    shape, lo, hi = event_gap_bound(reasoning, content)
    ct = rec["completion_tokens"]
    gap = (ct or 0) - len(events)
    rec["evgap"] = {"shape": shape, "gap": gap, "lo": lo, "hi": hi,
                    "nonascii": sum(1 for ch in reasoning + content if ord(ch) > 127)}
    if lo is not None and not (lo <= gap <= hi):
        ev = f"event-gap gap={gap} lo={lo} hi={hi} (events={len(events)} completion_tokens={ct})"
        rec["reason"] = ev if rec["valid"] else f"{rec['reason']}; {ev}"
        rec["valid"] = False
    return rec


def run_wave(base, words, target, max_tokens, seeds, markers, thinking, slack, rids, radix):
    """N threads, one streamed request each, all sent at once -> (records in seed order, {"mono", "wall"} send times)."""
    out = [None] * len(seeds)

    def work(j):
        try:
            out[j] = wave_request(base, words, target, max_tokens, seeds[j], markers, thinking, slack, rids[j], radix)
        except Exception as e:  # noqa: BLE001 - the record carries the reason
            out[j] = failed_record(f"{type(e).__name__}: {e}")
            out[j]["events"] = []

    ths = [threading.Thread(target=work, args=(j,), daemon=True) for j in range(len(seeds))]
    info = {"mono": _mono(), "wall": time.time()}
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=1800)
    for j, t in enumerate(ths):
        if t.is_alive():
            out[j] = failed_record("wave request still running after 1800 s")
            out[j]["events"] = []
    return out, info


def wave_stats(recs):
    """RT-10 window of one wave. W = [max first event, min last event]; agg = (count - 1) / |W| over the events inside
    W of every request; cover = |W| / median per-request decode span; guard = 2 x the pooled median inter-event gap.
    valid needs every record valid, W > 0 and cover >= COVER_MIN; reason = first failing check."""
    nan = float("nan")
    st = {"valid": False, "reason": None, "agg": nan, "window": nan, "cover": nan, "guard": nan, "w0": nan, "w1": nan}
    bad = next((r for r in recs if not r["valid"]), None)
    ev = [sorted(r.get("events") or []) for r in recs]
    if any(not e for e in ev):
        st["reason"] = bad["reason"] if bad else "no token events"
        return st
    w0, w1 = max(e[0] for e in ev), min(e[-1] for e in ev)
    span = statistics.median(e[-1] - e[0] for e in ev)
    gaps = [b - a for e in ev for a, b in zip(e, e[1:])]
    st.update(w0=w0, w1=w1, window=w1 - w0, guard=2.0 * statistics.median(gaps) if gaps else 0.0)
    if w1 > w0:
        count = sum(1 for e in ev for t in e if w0 <= t <= w1)
        st["agg"] = (count - 1) / (w1 - w0)
    st["cover"] = (w1 - w0) / span if w1 > w0 and span > 0 else 0.0
    if bad:
        st["reason"] = bad["reason"]
    elif st["cover"] < COVER_MIN:
        st["reason"] = f"cover={st['cover']:.3f}"
    else:
        st["valid"] = True
    return st


def steps_full_wave(timed, t_send, w0, w1, guard, n=4):
    """RT-1/RT-6/RT-12: an `INKLING2-BATCH join ... n=<N>` line received after the wave's send time and before W start,
    and no join or leave line received in [W start, W end - guard]. timed = [(line, receipt monotonic time)]."""
    own = False
    own_re = re.compile(rf" n={n}(\s|$)")
    for line, t in timed:
        if t is None:
            continue
        if t_send < t < w0 and line.startswith(JOIN_PREFIX) and own_re.search(line):
            own = True
        if w0 <= t <= w1 - guard and line.startswith((JOIN_PREFIX, LEAVE_PREFIX)):
            return False
    return own


def steps_full_spec_done(timed, rids, w0, w1, guard, n):
    """True when every request id of the wave has exactly one received `SPEC-DONE ... batch=<n>` server line and none
    of those lines was received in [W start, W end - guard] (a member that finished inside the window means the window
    did not hold all N). The line format is the engine's batched speculative done line (laiath-engine-base
    spec_decode/request_kind.rs). timed = [(line, receipt monotonic time)]; a line with no receipt time counts for the
    batch test only; a line of another request is ignored."""
    if not rids:
        return False
    for rid in rids:
        done_re = re.compile(rf"SPEC-DONE req={re.escape(rid)} path=\S+ finish=\S+ tokens=\d+ drafted=\d+ "
                             rf"accepted=\d+ batch=(\d+)")
        found = [(int(m.group(1)), t) for m, t in ((done_re.search(line), t) for line, t in timed) if m]
        if len(found) != 1:
            return False
        batch, t = found[0]
        if batch != n or (t is not None and w0 <= t <= w1 - guard):
            return False
    return True


def spec_done_guard(w):
    """Guard of one wave's window end when steps_full comes from SPEC-DONE lines: max(the wave's event-gap guard,
    2 x R), R = median over the members of their streamed span per verify round (features.m5_cycles). A verify round
    emits its tokens back to back, so the median event gap alone is about 0, while the first finisher's done line and
    its last token event race. None when a member has no round count or fewer than 2 events."""
    spans = []
    for r in w.get("recs") or []:
        ev = r.get("events") or []
        cycles = (r.get("features") or {}).get("m5_cycles")
        if len(ev) < 2 or not isinstance(cycles, (int, float)) or cycles <= 0:
            return None
        spans.append((max(ev) - min(ev)) / cycles)
    return max(w["guard"], 2.0 * statistics.median(spans)) if spans else None


def radix_count_grouped(timed, phases, expect, retested=0):
    """C-RADIX-COUNT for N > 1 (RT-2): lines are grouped by the driver phase that was running when they were received
    (phases = [(label, start monotonic)]); capture_ok += min(cold routes, stored captures) per group, so the
    interleaved captures of a wave pair with its cold routes. Same line format and verdict as radix_count."""
    starts = sorted(t for _, t in phases)
    groups = [[] for _ in range(len(starts) + 1)]  # group 0: received before the first phase (or no time)
    for line, t in timed:
        groups[bisect.bisect_right(starts, t) if t is not None else 0].append(line)
    cap = 0
    for g in groups:
        cold = sum(1 for l in g if l.startswith(RADIX_COLD_PREFIXES))
        stored = sum(1 for l in g if l.startswith("INKLING2-RADIX-CAPTURE ") and " stored=1 reason=ok" in l)
        cap += min(cold, stored)
    lines = [l for l, _ in timed]
    cold = sum(1 for l in lines if l.startswith(RADIX_COLD_PREFIXES))
    hit = sum(1 for l in lines if l.startswith("INKLING2-RADIX route=hit "))
    dis = sum(1 for l in lines if l.startswith("INKLING2-RADIX route=cold reason=disabled "))
    ok = cap == expect and cold == expect and hit == 0 and dis == retested
    return (f"PERF_RADIX_COUNT capture_ok={cap} cold={cold} hit={hit} disabled={dis} expect={expect} "
            f"verdict={'ok' if ok else 'FAIL'}"), ok


def conc_report(n_conc, waves, timed, source="inkling2"):
    """-> (wave lines, PERF_CONC summary line, ok). Sets w['steps_ok']; ok = every wave valid and steps_full == valid.
    source names the server lines steps_full is read from: inkling2 (join/leave lines) or spec-done (the batched
    speculative done lines, which also raises w['guard'] to spec_done_guard before the wave line is built)."""
    lines, steps = [], 0
    for k, w in enumerate(waves):
        if source == "spec-done":
            guard = spec_done_guard(w)
            if guard is not None:
                w["guard"] = guard
            w["steps_ok"] = bool(w["valid"] and guard is not None and steps_full_spec_done(
                timed, w.get("rids"), w["w0"], w["w1"], guard, n_conc))
        else:
            w["steps_ok"] = bool(w["valid"] and steps_full_wave(timed, w["t_send"], w["w0"], w["w1"], w["guard"],
                                                                n_conc))
        steps += w["steps_ok"]
        lines.append(f"PERF_CONC wave={k} valid={str(w['valid']).lower()} agg_tok_s={w['agg']:.3f} "
                     f"window_s={w['window']:.3f} cover={w['cover']:.3f} guard_ms={w['guard'] * 1000:.1f} "
                     f"steps_full={str(w['steps_ok']).lower()} reason={w['reason'] or '-'}")
        for j, r in enumerate(w.get("recs") or []):
            g = r.get("evgap") or {"shape": "none", "gap": None, "lo": None, "hi": None, "nonascii": 0}
            f = lambda v: "-" if v is None else v  # noqa: E731
            lines.append(f"PERF_EVGAP wave={k} req={j} shape={g['shape']} gap={f(g['gap'])} lo={f(g['lo'])} "
                         f"hi={f(g['hi'])} nonascii={g['nonascii']}")
    good = [w for w in waves if w["valid"]]
    med = lambda key: statistics.median(w[key] for w in good) if good else float("nan")  # noqa: E731
    covers = [w["cover"] for w in waves if not math.isnan(w["cover"])]
    summary = (f"PERF_CONC n={n_conc} waves={len(waves)} valid={len(good)} agg_tok_s={med('agg'):.3f} "
               f"window_s={med('window'):.3f} cover_min={min(covers) if covers else float('nan'):.3f} "
               f"steps_full={steps} steps_guard_ms={max((w['guard'] for w in good), default=0.0) * 1000:.1f}")
    return lines, summary, len(good) == len(waves) and steps == len(good)


def measure_concurrent(a, srv, words, target, max_tokens, markers, seeds, pw, sens, samplers, tenant_snap, smoke,
                       phases):
    """The N > 1 measured block: R waves (one in smoke), then P solo prefill requests, then the low-wave and
    low-prefill retests. -> (recs, waves, retested). phases collects (label, monotonic start) for the radix grouping;
    tenant windows are one per wave and per prefill request."""
    N, R, P = a.concurrency, (1 if smoke else a.requests), (0 if smoke else a.prefill_requests)
    recs, waves, retested = [], [], {}
    last_end = _now()

    def one_wave(k, radix, suffix, idx=None):
        phases.append((f"wave{k}{suffix}", _mono()))
        tenant_snap("start")
        rids = [f"perf{k * N + j + 1}{suffix}" for j in range(N)]
        rk, info = run_wave(srv.base, words, target, max_tokens, [seeds[k * N + j] for j in range(N)], markers,
                            a.thinking, a.prompt_slack, rids, radix)
        tenant_snap("end")
        t_end = time.time()
        st = wave_stats(rk)
        if not st["valid"]:
            for r in rk:
                if r["valid"]:
                    r["valid"], r["reason"] = False, st["reason"]
        for r in rk:
            r["t_send"], r["key"], r["kind"] = info["wall"], "fill", "wave"
            if not smoke:
                wall_check(a, pw, sens["cpu_crit_c"], r, k, samplers, t_end)
            r["cpu_c"] = cpu_temp()[0] if not smoke else None
        st["t_send"] = info["mono"]
        st["recs"] = rk
        st["rids"] = rids
        tenant_snap("commit", idx)
        return rk, st

    for k in range(R):
        if not smoke:
            print(idle_gap(k, last_end, 0.0, pw), flush=True)
        rk, st = one_wave(k, a.radix, "")
        recs.extend(rk)
        waves.append(st)
        last_end = _now()

    def one_prefill(j, radix, suffix, idx=None):
        u = N * R + j
        phases.append((f"prefill{j}{suffix}", _mono()))
        tenant_snap("start")
        t_send = time.time()
        rec = request(srv.base, words, target, a.prefill_max_tokens, seeds[u], markers, None, a.thinking,
                      a.prompt_slack, rid=f"perf{u + 1}{suffix}", radix=radix)
        tenant_snap("end")
        rec["t_send"], rec["key"], rec["kind"] = t_send, "fill", "prefill"
        wall_check(a, pw, sens["cpu_crit_c"], rec, u, samplers, time.time())
        rec["cpu_c"] = cpu_temp()[0]
        tenant_snap("commit", idx)
        return rec

    for j in range(P):
        print(idle_gap(R + j, last_end, 0.0, pw), flush=True)
        recs.append(one_prefill(j, a.radix, ""))
        last_end = _now()
    if smoke:
        return recs, waves, retested
    # RT-9: a decode wave below LOW_WAVE_RATIO x the median agg of the other waves is re-run whole, radix off
    aggs = {k: w["agg"] for k, w in enumerate(waves) if w["valid"]}
    for k in sorted(aggs):
        others = [v for kk, v in aggs.items() if kk != k]
        if not others:
            continue
        bound = LOW_WAVE_RATIO * statistics.median(others)
        if aggs[k] >= bound:
            continue
        _sleep(a.retest_idle_s)
        rk, st = one_wave(k, "off", "r", idx=k)
        outcome = pw.OUT_RECOVERED if st["valid"] and st["agg"] >= bound else pw.OUT_STILL_LOW
        print(f"PERF_CONC_RETEST wave={k} first_agg={aggs[k]:.3f} bound={bound:.3f} retest_agg={st['agg']:.3f} "
              f"outcome={outcome} action=retested requests={N}", flush=True)
        recs[k * N:(k + 1) * N] = rk
        waves[k] = st
        for j in range(N):
            retested[k * N + j] = outcome
    # prefill keeps the per-request retest (decode is not a metric of these solo requests)
    pre = [N * R + j for j in range(P)]
    grp = [{"req": i, "decode_tps": None, "prefill_tps": recs[i]["prefill_tps"]} for i in pre if recs[i]["valid"]]
    for i, _m, v, sib in pw.low_requests(grp):
        j = i - N * R
        first = recs[i]
        _sleep(a.retest_idle_s)
        rec = one_prefill(j, "off", "r", idx=R + j)
        back = rec["prefill_tps"] >= pw.LOW_RATIO * sib
        retested[i] = pw.OUT_RECOVERED if back else pw.OUT_STILL_LOW
        print(wall_retest_line(pw, i, first["wall"], v, sib, rec["prefill_tps"], retested[i], "prefill"), flush=True)
        recs[i] = rec
    return recs, waves, retested


def main(argv=None):
    pw0 = _perf_wall()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--platform-derived", help="required unless --smoke or --no-ratio")
    ap.add_argument("--ctx", type=int, required=True, help="platform-derived points ctx this run is compared with")
    ap.add_argument("--max-ctx", type=int, required=True)
    ap.add_argument("--pool-blocks", type=int)
    ap.add_argument("--prefill-chunk-size", type=int, help="server --prefill-chunk-size (argv, not env)")
    ap.add_argument("--env-allow", action="append", default=[], help="LAIATH_* names kept in the server env (repeat or comma-separate)")
    ap.add_argument("--fill", type=int, help="prompt fill cap: fill = min(N, max_ctx - 256 - max_tokens)")
    ap.add_argument("--prompt-key", action="append", default=[],
                    help="send prompts[KEY].content verbatim (needs --expect-prompt-tokens); repeatable, pairs by "
                         "position with --expect-prompt-tokens: one warm-up on the first key, then --requests per key")
    ap.add_argument("--prompts-file", default=str(me_client.REPO / "workloads" / "perf-sweep" / "prompts.json"))
    ap.add_argument("--expect-prompt-tokens", type=int, action="append", default=[],
                    help="E: prompt_tokens window [E, E + 64] in prompt mode (repeatable, one per --prompt-key)")
    ap.add_argument("--echo-prefix", action="append", default=[], metavar="PREFIX",
                    help="after the run print every server-log line starting with PREFIX as `PERF_ECHO <line>` (repeatable)")
    ap.add_argument("--metric", action="append", default=[], metavar="NAME=ID",
                    help="PERF_RATIO id of decode|prefill (repeatable; default decode=decode prefill=prefill)")
    ap.add_argument("--no-ratio", action="store_true", help="print PERF_RATIO_SKIPPED instead of PERF_RATIO")
    ap.add_argument("--bound-tol", type=float, default=0.05, help="PERF_IMPOSSIBLE above bound x (1 + tol)")
    ap.add_argument("--idle-margin-bytes", type=int, default=268435456, help="idle: free >= total - margin")
    ap.add_argument("--idle-loc", choices=["device", "system"], default=None,
                    help="gpu_free_mem loc= that counts as a readable idle card (default: own memory, incl. integrated GPU system memory)")
    ap.add_argument("--idle-poll-s", type=float, default=1.0)
    ap.add_argument("--thinking", choices=["off", "default"], default="off",
                    help="off: send thinking=false (default); default: omit the key (template default)")
    ap.add_argument("--radix", choices=("on", "off"), default="off",
                    help="off: send engine.disable_radix=1 (default); on: omit it (inkling2 radix route) and print PERF_RADIX_COUNT")
    ap.add_argument("--prompt-slack", type=int, default=0,
                    help="fill mode: accept prompt_tokens up to target + N (default 0)")
    ap.add_argument("--echo-last", action="append", default=[], metavar="PREFIX",
                    help="print PERF_SERVER_LAST <line> with the last server log line starting with PREFIX")
    ap.add_argument("--idle-wait-s", type=float, default=60.0)
    ap.add_argument("--vram-cap", type=int, help="bytes; prints PERF_PEAK_VRAM and fails a vacuous reading")
    ap.add_argument("--vram-floor", type=int, default=1)
    ap.add_argument("--requests", type=int, default=6,
                    help="measured requests; waves when --concurrency > 1")
    ap.add_argument("--concurrency", type=int, default=1, metavar="N",
                    help="N > 1: N co-batched streamed sessions per wave (--requests waves) plus --prefill-requests "
                         "solo requests; the decode point is the aggregate tok/s of a wave (default 1: sequential)")
    ap.add_argument("--steps-source", choices=("inkling2", "spec-done"), default="inkling2",
                    help="--concurrency > 1: server lines that show a wave ran co-batched: inkling2 join/leave lines "
                         "(default) or the batched speculative SPEC-DONE batch=<N> lines")
    ap.add_argument("--prefill-requests", type=int, default=3, metavar="P",
                    help="--concurrency > 1: solo requests after the waves for the prefill point")
    ap.add_argument("--prefill-max-tokens", type=int, default=64, help="--concurrency > 1: max_tokens of those requests")
    # test-only knobs (perf_wall defaults; no testset command passes them)
    ap.add_argument("--thermal-start-c", type=float, default=pw0.THERMAL_START_C, help=argparse.SUPPRESS)
    ap.add_argument("--thermal-wait-s", type=float, default=pw0.THERMAL_WAIT_S, help=argparse.SUPPRESS)
    ap.add_argument("--thermal-poll-s", type=float, default=5.0, help=argparse.SUPPRESS)
    ap.add_argument("--retest-idle-s", type=float, default=pw0.RETEST_IDLE_S, help=argparse.SUPPRESS)
    ap.add_argument("--heatsoak-ratio", type=float, default=0.90,
                    help="PERF_HEATSOAK when last/first of a metric is below this")
    ap.add_argument("--invalid-spread", type=float, default=0.25,
                    help="trimmed spread above this: PERF_POINT_INVALID, no PERF_RATIO, INFRA exit")
    ap.add_argument("--idle-size-tol-bytes", type=int, default=4 * 2**30,
                    help="loc=system: |probed size - machine total| above this is INFRA gpu-size-mismatch")
    ap.add_argument("--idle-min-free-bytes", type=int, default=None,
                    help="free floor of the idle check (default 0.6 x machine total for loc=system, 0 otherwise)")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", metavar="LIST",
                    help="fill mode: comma-separated fill-prompt seeds (each >= 1), one per measured request "
                         "(default 1..N); incompatible with --prompt-key and --ab-env")
    ap.add_argument("--tenant-max-share", type=float, metavar="X",
                    help="fail when another DRM client or the CPU reaches this busy share (0 < X <= 1) in a measured "
                         "request window (PERF_TENANT line; Linux /proc; not with --smoke)")
    ap.add_argument("--arm-check", action="append", default=[], metavar="USED|FALLBACK",
                    help="engine-line prefixes: used seen at least once, fallback never (repeatable)")
    ap.add_argument("--prefill-floor", type=str, help="prefill median tok/s floor")
    ap.add_argument("--ab-env", metavar="NAME=VAL", help="smoke only: second boot with NAME=VAL, replies must be equal")
    ap.add_argument("--ab-expect", action="append", default=[], metavar="PREFIX",
                    help="engine-line prefix the second boot must print (needs --ab-env)")
    clk = ap.add_mutually_exclusive_group()
    clk.add_argument("--freq-card", default="auto",
                     help="Linux: auto (default; sample every xe card, keep the one the server used), N (that DRM "
                          "card, checked against the server), off (no sampler: PERF_CLOCK_WARN, factor 0.75)")
    clk.add_argument("--freq-csv", help="Linux sampler CSV (freq_sampler.py sample) covering this run")
    clk.add_argument("--freq-log", help="Windows lock_freq_checker.ps1 -UtcTimestamps log covering this run")
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api.exe"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pw = pw0
    if a.ab_env and (not a.smoke or "=" not in a.ab_env):
        ap.error("--ab-env needs --smoke and NAME=VAL")
    if a.ab_expect and not a.ab_env:
        ap.error("--ab-expect needs --ab-env")
    if a.freq_card not in ("auto", "off") and not str(a.freq_card).isdigit():
        ap.error("--freq-card auto | off | <DRM card number>")
    if a.prompt_slack < 0:
        ap.error("--prompt-slack must be >= 0")
    if a.tenant_max_share is not None:
        if not 0 < a.tenant_max_share <= 1:
            ap.error("--tenant-max-share must be in (0, 1]")
        if a.smoke:
            ap.error("--tenant-max-share does not apply with --smoke")
    if a.prompt_key and a.fill:
        ap.error("--prompt-key and --fill are mutually exclusive")
    if a.prompt_key and not a.expect_prompt_tokens:
        ap.error("--prompt-key needs --expect-prompt-tokens")
    if a.expect_prompt_tokens and not a.prompt_key:
        ap.error("--expect-prompt-tokens needs --prompt-key")
    if len(a.prompt_key) != len(a.expect_prompt_tokens):
        raise SystemExit(f"ME_PERF FAIL {len(a.prompt_key)} --prompt-key but {len(a.expect_prompt_tokens)} "
                         "--expect-prompt-tokens (they pair by position)")
    if not (a.smoke or a.no_ratio or a.platform_derived):
        ap.error("--platform-derived is required unless --smoke or --no-ratio")
    metrics = {}
    for spec in a.metric:
        nm, eq, mid = spec.partition("=")
        if nm not in METRIC_NAMES or not eq or not mid:
            ap.error(f"--metric needs NAME=ID with NAME in decode|prefill, got {spec!r}")
        metrics[nm] = mid
    if not metrics:
        metrics = {nm: nm for nm in METRIC_NAMES}

    smoke = a.smoke
    conc = a.concurrency
    if conc < 1:
        ap.error("--concurrency must be >= 1")
    if conc > 1:
        if a.prompt_key or a.ab_env:
            ap.error("--concurrency > 1 does not apply with --prompt-key or --ab-env")
        if a.requests < 1 or a.prefill_requests < 0 or a.prefill_max_tokens < 1:
            ap.error("--requests >= 1, --prefill-requests >= 0 and --prefill-max-tokens >= 1 are needed")
        if not smoke and a.prefill_requests < 1:
            ap.error("--concurrency > 1 needs --prefill-requests >= 1 (the prefill point)")
    n_keys = max(1, len(a.prompt_key))
    n = 1 if smoke else a.requests * n_keys
    if conc > 1:  # N x R wave requests + P solo prefill requests; smoke: one wave
        n = conc if smoke else conc * a.requests + a.prefill_requests
    seeds = None
    if a.seeds is not None:
        if a.prompt_key:
            ap.error("--seeds does not apply with --prompt-key")
        if a.ab_env:
            ap.error("--seeds cannot be combined with --ab-env")
        try:
            seeds = [int(x) for x in a.seeds.split(",")]
        except ValueError:
            ap.error(f"--seeds needs comma-separated integers, got {a.seeds!r}")
        if any(s < 1 for s in seeds):
            ap.error("--seeds items must be >= 1")
        if len(seeds) != n:
            ap.error(f"--seeds has {len(seeds)} items but the run sends {n} measured requests")
    if a.radix == "on":
        if a.prompt_key:
            ap.error("--radix on does not apply with --prompt-key")
        if seeds is not None and len(set(seeds)) != len(seeds):
            ap.error("--radix on needs distinct --seeds")
    max_tokens = a.max_tokens or (64 if smoke else 256)
    target = fill_target(a.max_ctx, max_tokens)
    if a.fill:
        target = min(a.fill, target)
    mode = "smoke" if smoke else "measure"
    ok_word, fail_word = ("SMOKE-PASS", "SMOKE-FAIL") if smoke else ("PASS", "FAIL")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    markers = me_client.manifest_markers(manifest)
    read_bounds = not (smoke or a.no_ratio)
    if conc > 1 and a.platform_derived:  # the basis must be derived for this batch (absent key counts as 1)
        batch = json.loads(Path(a.platform_derived).read_text(encoding="utf-8")).get("batch", 1)
        if batch != conc:
            print(f"PERF_CONC FAIL batch={batch} n={conc}", flush=True)
            return 1
    bounds = point_bounds(a.platform_derived, a.ctx) if read_bounds else None
    pk, words, pks = None, None, []
    if a.prompt_key:
        prompts = json.loads(Path(a.prompts_file).read_text(encoding="utf-8"))
        for key, expect in zip(a.prompt_key, a.expect_prompt_tokens):
            if key not in prompts:
                raise SystemExit(f"ME_PERF FAIL no prompts entry {key} in {a.prompts_file}")
            pks.append({"key": key, "content": prompts[key]["content"], "window": (expect, expect + PROMPT_WINDOW)})
        pk = pks[0]
        head = f"prompt={','.join(a.prompt_key)}"
    else:
        words = load_words(a.gguf, manifest)
        head = f"fill={target}"

    if a.prompt_slack and target + a.prompt_slack + max_tokens > a.max_ctx:
        ap.error(f"--prompt-slack {a.prompt_slack}: target {target} + slack + max_tokens {max_tokens} > max_ctx {a.max_ctx}")
    print(f"ME_PERF ctx={a.ctx} max_ctx={a.max_ctx} {head} requests={n} mode={mode} "
          f"max_tokens={max_tokens}", flush=True)
    if a.thinking != "off" or a.prompt_slack or a.radix == "on":
        print(f"PERF_REQ thinking={a.thinking} prompt_slack={a.prompt_slack}"
              + (" radix=on" if a.radix == "on" else ""), flush=True)
    if seeds is not None:
        print("PERF_SEEDS seeds=" + ",".join(str(s) for s in seeds), flush=True)
    machine_total = machine_total_bytes()
    pre = idle_read(a.idle_margin_bytes, a.idle_poll_s, a.idle_wait_s, a.idle_loc, a.idle_min_free_bytes,
                    machine_total)
    print(f"PERF_HOST host={socket.gethostname()} device={pre['name']} pci={host_pci()}", flush=True)
    print(idle_line("PERF_GPU_IDLE", pre), flush=True)
    if pre["loc"] == "system" and machine_total and abs(pre["size"] - machine_total) > a.idle_size_tol_bytes:
        print(f"INFRA gpu-size-mismatch size={pre['size']} machine_total={machine_total}", flush=True)
        return EXIT_INFRA
    if not pre["ok"]:
        loc_ok = pre["loc"] == a.idle_loc if a.idle_loc else own_memory(pre["loc"], pre["integrated"])
        if pre["free"] >= 0 and loc_ok:  # readable, another tenant holds the card
            why = " reason=free-below-floor" if pre.get("avail", pre["free"]) < pre["floor"] else ""
            print(f"INFRA gpu-busy free={pre['free']} total={pre['size']} wait_s={pre['wait']:.1f}{why}", flush=True)
            return EXIT_INFRA
        print("ME_PERF FAIL gpu-not-idle", flush=True)
        return 1
    env = me_client.strip_env(os.environ, [n for x in a.env_allow for n in x.split(",") if n])
    argv_extra = add_server_flag(list(manifest["server_args"]), "--max-ctx", a.max_ctx)
    if a.pool_blocks:
        argv_extra = add_server_flag(argv_extra, "--pool-blocks", a.pool_blocks)
    if a.prefill_chunk_size:
        argv_extra = add_server_flag(argv_extra, "--prefill-chunk-size", a.prefill_chunk_size)
    srv = me_client.Server(a.exe, a.gguf, argv_extra, env, out)
    recs, retested, sens = [], {}, dict(NO_SENSORS)  # retested: request index -> recovered | still-low
    waves, phases = [], []  # N > 1: wave stats; (phase label, monotonic start) for the radix grouping
    run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
    samplers, clock_reason, busy = [], None, {}
    if not smoke:
        (out / "prefill_freq.stop").unlink(missing_ok=True)
        samplers, clock_reason = start_samplers(a, out)
    peak_line, vacuous = None, False
    tenant = {"snaps": [], "cpus": [], "times": [], "reason": None, "pid": 0}
    try:
        free_before = me_client.gpu_free_bytes() if a.vram_cap else None
        srv.start()
        if srv.wait_ready():
            print_weights(srv)
            print_kv_pool(srv)
            if not smoke and a.thermal_start_c > 0:
                _, th_line = thermal_gate(a.thermal_start_c, a.thermal_wait_s, a.thermal_poll_s, pw)
                print(th_line, flush=True)  # O3: a warm box is reported (state=warm), never INFRA
            if not smoke:
                sens = {**NO_SENSORS, **(pw.sensors() or {})}
                print(pw.sensors_line(sens), flush=True)
                cool_min = 0.0   # no idle gap between a case's requests; only a retest waits (--retest-idle-s)
                phases.append(("warmup", _mono()))
                request(srv.base, words, target, max_tokens, 0, markers, pk, a.thinking, a.prompt_slack,
                        radix=a.radix)  # warm-up, not measured
                last_end = _now()
            tenant_snap = _tenant_snapper(a, srv, tenant)
            if conc > 1:
                recs, waves, retested = measure_concurrent(a, srv, words, target, max_tokens, markers,
                                                           seeds or list(range(1, n + 1)), pw, sens, samplers,
                                                           tenant_snap, smoke, phases)
            for i in range(n if conc == 1 else 0):
                cur = pks[i // a.requests] if (pks and not smoke) else pk  # n = requests x keys, key order
                if not smoke:
                    print(idle_gap(i, last_end, cool_min, pw), flush=True)  # O4: idle gap only, no thermal wait
                tenant_snap("start")  # tenant window = this request only (not the idle gap)
                t_send = time.time()
                rec = request(srv.base, words, target, max_tokens, seeds[i] if seeds else i + 1, markers, cur,
                              a.thinking, a.prompt_slack, rid=f"perf{i + 1}", radix=a.radix)
                tenant_snap("end")
                rec["t_send"] = t_send
                if not smoke:
                    t_end = time.time()
                    last_end = _now()
                    wall_check(a, pw, sens["cpu_crit_c"], rec, i, samplers, t_end)  # label only, no exclusion
                rec["cpu_c"] = cpu_temp()[0] if not smoke else None
                rec["key"] = cur["key"] if cur else "fill"
                recs.append(rec)
                tenant_snap("commit")
            if not smoke and conc == 1:
                # retest pass (wall-simplify-plan sec. 1): a request below LOW_RATIO x its siblings' median is re-run
                # once after RETEST_IDLE_S idle, same seed, radix off for this call only (O1); the retest replaces it
                lows = {}
                for key in dict.fromkeys(r["key"] for r in recs):
                    grp = [{"req": i, "decode_tps": r["decode_tps"], "prefill_tps": r["prefill_tps"]}
                           for i, r in enumerate(recs) if r["valid"] and r["key"] == key]
                    for req, m, v, sib in pw.low_requests(grp):
                        lows.setdefault(req, []).append((m, v, sib))
                for i in sorted(lows):
                    first = recs[i]
                    cur = pks[i // a.requests] if pks else pk
                    _sleep(a.retest_idle_s)
                    tenant_snap("start")
                    t_send = time.time()
                    rec = request(srv.base, words, target, max_tokens, seeds[i] if seeds else i + 1, markers, cur,
                                  a.thinking, a.prompt_slack, rid=f"perf{i + 1}r", radix="off")
                    tenant_snap("end")
                    rec["t_send"] = t_send
                    wall_check(a, pw, sens["cpu_crit_c"], rec, i, samplers, time.time())
                    rec["cpu_c"] = cpu_temp()[0]
                    rec["key"] = first["key"]
                    tenant_snap("commit", i)
                    back = all(rec[m] >= pw.LOW_RATIO * sib for m, _, sib in lows[i])  # nan (invalid) -> still low
                    retested[i] = pw.OUT_RECOVERED if back else pw.OUT_STILL_LOW
                    for m, v, sib in lows[i]:   # one line per low metric (monitor plots it on that chart only)
                        print(wall_retest_line(pw, i, first["wall"], v, sib, rec[m], retested[i],
                                               m.replace("_tps", "")), flush=True)
                    recs[i] = rec
            if a.vram_cap:
                free_after = me_client.gpu_free_bytes()
                peak_line, vacuous = me_client.peak_vram_reading(srv.base, free_before, free_after,
                                                                 a.vram_cap, a.vram_floor)
            if samplers and getattr(srv, "proc", None) is not None:
                busy = _prefill_freq().pid_drm_busy(srv.proc.pid)  # the device(s) the server really ran on
    finally:
        code = srv.stop()
        if samplers:
            (out / "prefill_freq.stop").write_text("", encoding="utf-8")
            for _, proc, _ in samplers:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    clock_card = None
    if samplers and clock_reason is None:
        clock_card, csv_p, clock_reason = pick_card(a, samplers, busy)
        if csv_p is not None:
            a.freq_csv = str(csv_p)
    if not recs:
        print(f"ME_PERF {fail_word} server not ready, exit={code}")
        return 1
    timed = None
    if conc > 1:  # (line, receipt monotonic time); a fake without snapshot_timed has no times
        timed = (srv.snapshot_timed() if hasattr(srv, "snapshot_timed") else [(l, None) for l in srv.snapshot()])
        timed = [(l.rstrip("\r\n"), t) for l, t in timed]
    main_snap = [l.rstrip("\r\n") for l in srv.snapshot()] if timed is None else [l for l, _ in timed]
    echo_lines = [l for l in main_snap if any(l.startswith(p) for p in a.echo_prefix)]
    post_wait = 0.0 if a.idle_loc == "system" else a.idle_wait_s
    post = idle_read(a.idle_margin_bytes, a.idle_poll_s, post_wait, a.idle_loc, a.idle_min_free_bytes,
                     machine_total)
    print(idle_line("PERF_GPU_IDLE_POST", post), flush=True)
    if a.idle_loc == "system":
        print("PERF_IDLE_POST verdict=excluded loc=system", flush=True)
    for prefix in a.echo_last:
        hits = [l for l in main_snap if l.startswith(prefix)]
        if hits:
            print(f"PERF_SERVER_LAST {hits[-1]}", flush=True)
    ab = ab_boots(a, words, target, max_tokens, markers, argv_extra, env, out, recs[0], pk) if a.ab_env else None

    for i, r in enumerate(recs):
        print(f"PERF_POINT req={i} key={r.get('key', 'fill')} valid={str(r['valid']).lower()} prefill_tps={r['prefill_tps']} "
              f"decode_tps={r['decode_tps']} prompt_tokens={r['prompt_tokens']} "
              f"completion_tokens={r['completion_tokens']} finish_reason={r['finish_reason']} "
              f"prefill_tokens={r['prefill_tokens']} cpu_c={temp_str(r.get('cpu_c'))}"
              + (pw.point_suffix(r["wall"], i in retested) if "wall" in r else ""), flush=True)
        if not r["valid"]:
            print(f"PERF_INVALID req={i} reason={r['reason']}", flush=True)
        print(f"PERF_REPLY req={i} text={json.dumps(r['text'])}", flush=True)
    print(f"PERF_CONTENT markers={sum(r['markers'] for r in recs)} loops={sum(r['loop'] for r in recs)}")
    sample = " ".join(recs[0]["text"][:200].split())
    print(f"PERF_SAMPLE req=0 text={sample}")
    print(mtp_line(recs))
    for l in echo_lines:
        print(f"PERF_ECHO {l}", flush=True)
    if peak_line:
        print(peak_line, flush=True)
    valid = [r for r in recs if r["valid"]]
    good = valid  # the graded list: every valid final record in request order (DA-9, the one site; no exclusion)
    all_ok = len(valid) == n
    pre_recs = [r for r in valid if r.get("kind") == "prefill"] if conc > 1 else valid  # the prefill point's records
    if conc > 1:
        w_lines, c_line, c_ok = conc_report(conc, waves, timed, a.steps_source)
        if a.steps_source == "spec-done":
            print("PERF_STEPS source=spec-done", flush=True)
        for l in w_lines + [c_line]:
            print(l, flush=True)
        all_ok = all_ok and c_ok
    if not smoke:
        print(wall_summary(pw, a, recs, retested, sens, samplers), flush=True)
    all_ok = check_lines(a, main_snap, pre_recs, ab, len(retested)) and all_ok and (post["ok"] or a.idle_loc == "system")
    if a.radix == "on":
        if conc > 1:
            rc_line, rc_ok = radix_count_grouped(timed, phases, n if smoke else n + 1, len(retested))
        else:
            rc_line, rc_ok = radix_count(main_snap, n if smoke else n + 1, len(retested))
        print(rc_line, flush=True)
        all_ok = all_ok and rc_ok
    if a.tenant_max_share is not None:
        t_state, t_line = tenant_result(a.tenant_max_share, tenant)
        print(t_line, flush=True)
        all_ok = all_ok and t_state == "ok"
    dec, pre_vals = [r["decode_tps"] for r in good], [r["prefill_tps"] for r in good]
    if conc > 1:  # decode = aggregate tok/s of each valid wave, prefill = the solo prefill requests
        dec, pre_vals = [w["agg"] for w in waves if w["valid"]], [r["prefill_tps"] for r in pre_recs]
    if not smoke and good and (conc == 1 or (dec and pre_vals)):
        tsp = {"decode": trimmed_spread(dec), "prefill": trimmed_spread(pre_vals)}
        print(f"PERF_SPREAD decode={spread(dec)} prefill={spread(pre_vals)}"
              + "".join(f" trimmed_{m}={v}" for m, v in tsp.items() if v is not None))
        for m, vals in (("prefill", pre_vals), ("decode", dec)):
            ratio = vals[-1] / vals[0] if vals[0] else float("nan")
            print(f"PERF_TREND metric={m} first={vals[0]} last={vals[-1]} ratio={ratio:.3f} n={len(vals)}", flush=True)
            if ratio < a.heatsoak_ratio:
                print(f"PERF_HEATSOAK metric={m} ratio={ratio:.3f} first_c={temp_str(good[0].get('cpu_c'))} "
                      f"last_c={temp_str(good[-1].get('cpu_c'))}", flush=True)
        if all_ok and a.no_ratio:
            print("PERF_RATIO_SKIPPED reason=no-ratio")
        elif all_ok and any(tsp[m] is not None and tsp[m] > a.invalid_spread for m in metrics):
            for m in metrics:
                if tsp[m] is not None and tsp[m] > a.invalid_spread:
                    print(f"PERF_POINT_INVALID metric={m} trimmed_spread={tsp[m]:.3f} limit={a.invalid_spread:g}",
                          flush=True)
            return EXIT_INFRA
        elif all_ok:
            chunk_ok, chunk_line = chunk_check(a.platform_derived, _run_chunk(a, manifest))
            print(chunk_line, flush=True)
            all_ok = chunk_ok
        if all_ok and not a.no_ratio:
            wb, kvb, sha = basis_fields(a.platform_derived, a.ctx)
            print(f"PERF_BASIS ctx={a.ctx} weight_bytes={wb} kv_bytes={kvb} decode_bound={bounds[0]} "
                  f"prefill_bound={bounds[1]} profile_sha={sha}", flush=True)
            ref_mhz, raw = derived_extra(a.platform_derived, a.ctx)
            # speculative round: the bound is basis accept_len tokens per round; the run's measured tokens per
            # round normalize the measured decode (value / scale; base stays the perf-targets bound, as the clock
            # factor does for prefill); the raw-roofline ceiling (PERF_IMPOSSIBLE) is taken at the run's acceptance
            a_scale, a_line = spec_accept(a.platform_derived, good)
            if a_line:
                print(a_line, flush=True)
                if raw.get("decode"):
                    raw["decode"] *= a_scale
            factor, clock_line, _warned = prefill_clock(a, pre_recs if conc > 1 else good, ref_mhz, clock_card,
                                                        clock_reason, run_id)
            print(clock_line, flush=True)
            rows = []
            for name, vals, base in (("decode", dec, bounds[0]), ("prefill", pre_vals, bounds[1])):
                if name not in metrics:
                    continue
                med = unscaled = statistics.median(vals)
                if name == "prefill" and factor != 1.0:
                    b_clk = bound_at_clock(a.platform_derived, a.ctx, factor, base)
                    print(f"PERF_RAW roofline.prefill={med} clock_factor={factor:.4f} "
                          f"bound_at_clock={b_clk if b_clk is not None else base * factor} run={run_id}")
                    med = med / factor if b_clk is None else med * base / b_clk
                if name == "decode" and a_scale != 1.0:
                    print(f"PERF_RAW roofline.decode={med} accept_scale={a_scale:.4f} run={run_id}")
                    med = med / a_scale
                rows.append((name, med, unscaled, base))
            for name, med, unscaled, base in rows:
                # impossible = above the raw (no-penalty) roofline as run; a basis without raw keys: the bound itself
                lim, val = (raw[name], unscaled) if raw.get(name) else (base, med)
                if val > lim * (1 + a.bound_tol):
                    all_ok = False
                    print(f"PERF_IMPOSSIBLE metric={name} median={val} bound={lim} tol={a.bound_tol}", flush=True)
            if all_ok:
                for name, med, unscaled, base in rows:
                    if name == "decode" and med > base * (1 + PENALTY_WARN_TOL):
                        print(f"PERF_PENALTY_WARN decode={med} penalized_bound={base} raw_bound={raw['decode']} "
                              "(measured above the tier-penalized bound: the tier penalty is too high here)")
                    print(f"PERF_RATIO roofline.{metrics[name]}={med} base={base} ratio={med / base}")
                    if raw.get(name):  # internal trace only: user reports / grading read PERF_RATIO (penalized)
                        # raw roofline: no clock scaling on either side (measured as run, bound at the ref clock)
                        print(f"PERF_RAW_ROOFLINE roofline.{metrics[name]}={unscaled} raw_bound={raw[name]} "
                              f"raw_pct={100.0 * unscaled / raw[name]:.2f}")
    all_ok = all_ok and not vacuous
    if smoke:
        print(f"ME_PERF {ok_word if all_ok else fail_word}")
    else:
        print(f"ME_PERF {ok_word if all_ok else fail_word} valid={len(valid)}/{n} graded={len(good)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
