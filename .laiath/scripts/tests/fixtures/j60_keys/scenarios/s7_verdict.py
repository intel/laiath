#!/usr/bin/env python3
"""Verdict parser for the #1490 live host-tier cases (V10 canary, V11 cheap, V12 scaled, V13 full).

Inputs: the server log (tracing output, DEBUG for laiath_cache::radix) and the run record JSON written by
host_tier_live.py (request windows as epoch seconds, outputs, usage, pin/demote payloads).

Event formats (plan.md DA-7; matched tolerantly: quoted values and `Variant { .. }` Debug payloads are normalised):
  radix_tier_transition path_tag from to reason pin bytes token_len
  cache_session_pin handle path_tag mode outcome token_len
  cache_session_attach handle path_tag token_len
  kv_host_restore_ok path_tag bytes n_blocks
  restore_wrapper path_tag entry_tier entry_token_len needs_restore restore_src
  [kv_pool] / [kv_host_tier] / [pin_budget] lines are echoed so the testset evidence patterns see them.

Binding rule (RT-04): a path_tag is bound to a handle only by cache_session_attach / cache_session_pin events; a tag
bound to >= 2 handles FAILs (ambiguous_tags); unbound tags (split / internal nodes) are counted internal_tier_events and
never attributed to a pin flavour.  Never by byte size or timestamp proximity.

Usage:  s7_verdict.py --rung canary|cheap|scaled|full --log LOG --record REC      |      s7_verdict.py --selftest
Exit 0 on PASS, 1 on FAIL.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone

PAD = 0.02  # seconds of slack around a request window (client and server share the host clock)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TS = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.(\d+))?")
KV = re.compile(r'(\w+)=("[^"]*"|\S+)')
ECHO = re.compile(r"\[kv_pool\]|\[kv_host_tier\]|\[pin_budget\]")
USM_SHARED = re.compile(r"\[USM_CALLER\] (?:GpuDevice::alloc|laiath_gpu_malloc_device) bytes=\d+ <- \S*shared_kv_backing\.rs")


def parse_ts(line):
    m = TS.search(line)
    if not m:
        return None
    y, mo, d, h, mi, s, frac = m.groups()
    us = int(((frac or "0") + "000000")[:6])
    dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), us, tzinfo=timezone.utc)
    return dt.timestamp()


def norm(line):
    line = ANSI.sub("", line)
    line = re.sub(r"\b(\w+) \{[^}]*\}", r"\1", line)  # `HostResident { id: HostId(3), bytes: 9 }` -> HostResident
    return re.sub(r"Some\((\w+)\)", r"\1", line)


class Log:
    def __init__(self, text):
        self.ev, self.echo, self.usm_shared = [], [], 0
        for raw in text.splitlines():
            line = norm(raw)
            if USM_SHARED.search(line):
                self.usm_shared += 1
            if ECHO.search(line):
                self.echo.append(line.strip())
            kind = None
            if "radix_tier_transition" in line:
                kind = "tr"
            elif re.search(r"\bcache_session_attach\b", line):
                kind = "attach"
            elif re.search(r"\bcache_session_pin\b", line):
                kind = "pin"
            elif "kv_host_restore_ok" in line:
                kind = "hrok"
            elif "kv_host_restore_fail" in line:
                kind = "hrfail"
            elif re.search(r"\brestore_wrapper\b", line):
                kind = "rw"
            if not kind:
                continue
            d = {k: v.strip('"') for k, v in KV.findall(line)}
            d["k"], d["t"] = kind, parse_ts(line)
            if "path_tag" in d:
                d["path_tag"] = d["path_tag"].lower()
            self.ev.append(d)
        self.tag2h = defaultdict(set)
        for e in self.ev:
            if e["k"] in ("attach", "pin") and "path_tag" in e and "handle" in e:
                self.tag2h[e["path_tag"]].add(str(e["handle"]))
        self.ambiguous = sorted(t for t, hs in self.tag2h.items() if len(hs) >= 2)
        first = {}
        for e in self.ev:
            if e["k"] == "attach" and e["t"] is not None:
                first.setdefault(e["path_tag"], e["t"])
        self.first_attach = first

    def of(self, kind, tags=None, w=None):
        out = []
        for e in self.ev:
            if e["k"] != kind:
                continue
            if tags is not None and e.get("path_tag") not in tags:
                continue
            if w is not None and not (e["t"] is not None and w[0] - PAD <= e["t"] <= w[1] + PAD):
                continue
            out.append(e)
        return out

    def session_tags(self, handle):
        h = str(handle)
        bound = {t for t, hs in self.tag2h.items() if h in hs}
        pinned = {e["path_tag"] for e in self.ev if e["k"] == "pin" and str(e.get("handle")) == h
                  and e.get("outcome") in ("pinned", "refreshed", "ok")}
        return bound, pinned


def reused(req):
    if not req or req.get("prompt_tokens") is None or req.get("actual_prefill_tokens") is None:
        return -1
    return req["prompt_tokens"] - req["actual_prefill_tokens"]


def req_of(rec, session, kind):
    for r in rec.get("requests", []):
        if r.get("session") == session and r.get("kind") == kind:
            return r
    return None


def win(r):
    return (r["t0"], r["t1"]) if r else (1e18, 1e18)


def classify_demote(raw, host_hint):
    """Decision-echo outcome of a POST /v1/admin/cache/demote payload."""
    if not isinstance(raw, dict):
        return "no_response"
    if raw.get("pinned_refused", 0) >= 1:
        return "pinned_refused"
    if raw.get("demoted_to_host", 0) >= 1:
        return "demoted_to_host"
    if host_hint and raw.get("demoted", 0) == 0:
        return "already_host"
    return "other"


def tier_count(log, tags, **eq):
    return [e for e in log.of("tr", tags) if all(e.get(k) == v for k, v in eq.items())]


def device_flavour(log, rec, name):
    """Hard / legacy rule (RT-01): no tier event of any kind on its pinned tags; replay hit on device."""
    s = rec["sessions"][name]
    bound, pinned = log.session_tags(s["handle"])
    events = [e for e in log.of("tr", pinned)]
    rep, ref = req_of(rec, name, "replay"), req_of(rec, name, "ref")
    rws = log.of("rw", bound, win(rep))
    hit = (any(e.get("entry_tier") == "Resident" and e.get("needs_restore") == "false" for e in rws)
           and not any(e.get("restore_src") in ("host", "disk") for e in rws))
    reuse_ok = reused(rep) >= 0 and reused(rep) >= reused(ref)
    return len(events), hit and reuse_ok, reuse_ok


def soft_flavour(log, rec, name):
    s = rec["sessions"][name]
    bound, pinned = log.session_tags(s["handle"])
    pressure = [e for e in log.of("tr", pinned) if e.get("to") == "HostResident"
                and e.get("reason") in ("reactive_alloc", "proactive_reserve")]
    disk = [e for e in log.of("tr", pinned) if e.get("to") in ("OnDisk", "deleted")]
    rep, ref = req_of(rec, name, "replay"), req_of(rec, name, "ref")
    w = win(rep)
    rws = log.of("rw", bound, w)
    host_rw = any(e.get("restore_src") == "host" for e in rws)
    ok_ev = bool(log.of("hrok", bound, w))
    tr_restore = any(e.get("from") == "HostResident" and e.get("reason") == "restore" for e in log.of("tr", bound, w))
    resident_hit = any(e.get("entry_tier") == "Resident" and e.get("needs_restore") == "false" for e in rws)
    reuse_ok = reused(rep) >= 0 and reused(rep) >= reused(ref)
    if host_rw and ok_ev and tr_restore:
        recall = "host_restore" if reuse_ok else "recomputed"
    elif resident_hit:
        recall = "resident" if reuse_ok else "recomputed"
    else:
        recall = "recomputed" if rws else "no_hit"
    return len(pressure), len(disk), recall, reuse_ok


def outputs_match(rec, names):
    for n in names:
        rep, ref, t1 = req_of(rec, n, "replay"), req_of(rec, n, "ref"), req_of(rec, n, "turn1")
        if not rep or rep.get("output") not in ((ref or {}).get("output"), (t1 or {}).get("output")):
            return False
    return True


def verdict_scaled(rung, log, rec):
    full = rung == "full"
    S = rec["sessions"]
    names = [n for n, s in S.items() if s.get("flavor") in ("soft", "hard", "legacy")]
    bad = []
    pins = {s["flavor"]: s.get("pin") for n, s in S.items() if s.get("flavor") in ("soft", "hard", "legacy")}
    soft_n = next(n for n, s in S.items() if s.get("flavor") == "soft")
    hard_n = next(n for n, s in S.items() if s.get("flavor") == "hard")
    leg_n = next((n for n, s in S.items() if s.get("flavor") == "legacy"), None)
    pr = rec.get("pressure", {})
    if pr.get("outcome") != "ok":
        bad.append("pressure_insufficient")
    h_ev, h_hit, h_reuse = device_flavour(log, rec, hard_n)
    s_press, s_disk, s_recall, s_reuse = soft_flavour(log, rec, soft_n)
    # LRU reached past the hard entry: a path attached after B's last request was demoted off the device.
    hard_last = max(r["t1"] for r in rec["requests"] if r.get("session") == hard_n and r["kind"] in ("turn1", "ref"))
    pinned_tags = set()
    for n in names:
        pinned_tags |= log.session_tags(S[n]["handle"])[1]
    passed = [e for e in log.of("tr") if e.get("from") in ("Resident", "Backed") and e.get("to") in ("HostResident", "OnDisk", "deleted")
              and e.get("path_tag") in log.first_attach and log.first_attach[e["path_tag"]] > hard_last
              and e.get("path_tag") not in pinned_tags]
    lru = bool(passed)
    reactive = [e for e in log.of("tr") if e.get("to") == "HostResident" and e.get("reason") == "reactive_alloc"]
    pressure = [e for e in log.of("tr") if e.get("to") == "HostResident" and e.get("reason") in ("reactive_alloc", "proactive_reserve")]
    unpinned_disk = [e for e in log.of("tr") if e.get("to") == "OnDisk" and e.get("path_tag") not in pinned_tags]
    internal = [e for e in log.of("tr") if e.get("path_tag") not in log.tag2h]
    dem = {}
    for n in names:
        raw = S[n].get("demote")
        dem[S[n]["flavor"]] = classify_demote(raw, host_hint=(S[n]["flavor"] == "soft" and s_press >= 1))
    ev_delta = rec.get("evictions_after", 0) - rec.get("evictions_before", 0)
    match = outputs_match(rec, names)

    f = [("pin_soft", pins.get("soft")), ("pin_hard", pins.get("hard"))]
    if full:
        f.append(("legacy_pin", pins.get("legacy")))
    f += [("hard_tier_events", h_ev), ("hard_replay_device_hit", str(h_hit).lower()), ("hard_reuse_ok", str(h_reuse).lower()),
          ("lru_passed_hard", str(lru).lower()),
          ("soft_pressure_host", s_press), ("soft_disk_events", s_disk), ("soft_recall", s_recall), ("soft_reuse_ok", str(s_reuse).lower())]
    l_ev = l_hit = None
    if full:
        l_ev, l_hit, _ = device_flavour(log, rec, leg_n)
        f += [("legacy_tier_events", l_ev), ("legacy_replay_device_hit", str(l_hit).lower())]
    f += [("reactive_alloc_host_demotes", len(reactive)), ("pressure_host_demotes", len(pressure)),
          ("unpinned_disk_spills", len(unpinned_disk)), ("evictions_delta", ev_delta),
          ("demote_hard", dem.get("hard")), ("demote_soft", dem.get("soft"))]
    if full:
        f.append(("demote_legacy", dem.get("legacy")))
    f += [("restored_outputs_match", str(match).lower()), ("internal_tier_events", len(internal)),
          ("ambiguous_tags", len(log.ambiguous))]

    for fl, v in pins.items():
        if v != "pinned":
            bad.append(f"pin_{fl}={v}")
    if log.ambiguous:
        bad.append("ambiguous_tags")
    if h_ev:
        bad.append("hard_tier_events")
    if not h_hit:
        bad.append("hard_replay_not_device_hit")
    if not lru:
        bad.append("lru_not_past_hard")
    if s_press < 1:
        bad.append("soft_never_pressure_demoted")
    if s_disk:
        bad.append("soft_disk_events")
    if s_recall not in (("host_restore", "resident") if full else ("host_restore",)):
        bad.append(f"soft_recall={s_recall}")
    if (len(pressure) if full else len(reactive)) < 1:
        bad.append("no_pressure_host_demote")
    if ev_delta < 1:
        bad.append("no_evictions")
    if dem.get("hard") != "pinned_refused":
        bad.append("demote_hard")
    if dem.get("soft") not in ("demoted_to_host", "already_host"):
        bad.append("demote_soft")
    if not match:
        bad.append("restored_outputs_mismatch")
    if full:
        if l_ev or not l_hit:
            bad.append("legacy_not_device_resident")
        if dem.get("legacy") != "pinned_refused":
            bad.append("demote_legacy")
        if not unpinned_disk:
            bad.append("no_unpinned_disk_spill")
    return "S7_RESULT", "S7", f, bad


def verdict_cheap(log, rec):
    S = rec["sessions"]["S"]
    bound, _ = log.session_tags(S["handle"])
    dw = (rec["demote"]["t0"], rec["demote"]["t1"])
    o1, o2, o0 = req_of(rec, "S", "ref"), req_of(rec, "S", "replay"), req_of(rec, "S", "turn1")
    w2 = win(o2)
    dem = [e for e in log.of("tr", bound, dw) if e.get("to") == "HostResident" and e.get("reason") == "explicit_demote"]
    rw = [e for e in log.of("rw", bound, w2) if e.get("restore_src") == "host"]
    ok = log.of("hrok", bound, w2)
    tr = [e for e in log.of("tr", bound, w2) if e.get("from") == "HostResident" and e.get("reason") == "restore"]
    events = len(rw) + len(ok) + len(tr)
    out = "resident" if o2.get("output") == o1.get("output") else ("cold" if o2.get("output") == o0.get("output") else "no")
    reuse_ok = reused(o1) > 0 and reused(o2) >= reused(o1)
    bad = []
    if len(dem) != 1:
        bad.append("explicit_host_demote")
    if events != 3 or not (rw and ok and tr):
        bad.append("host_restore_events")
    if out == "no":
        bad.append("restored_output_mismatch")
    if not reuse_ok:
        bad.append("host_reuse")
    if rec["demote"].get("outcome") != "demoted_to_host":
        bad.append("demote_outcome=" + str(rec["demote"].get("outcome")))
    f = [("explicit_host_demote", len(dem)), ("host_restore_events", events), ("restored_output_matches", out),
         ("host_reuse_ok", str(reuse_ok).lower()), ("reused_o1", reused(o1)), ("reused_o2", reused(o2)),
         ("demote_outcome", rec["demote"].get("outcome")), ("ambiguous_tags", len(log.ambiguous))]
    if log.ambiguous:
        bad.append("ambiguous_tags")
    return "CHEAP_RESULT", "CHEAP", f, bad


def verdict_canary(log, rec):
    c = rec["canary"]
    pool = any("[kv_pool]" in l and "alloc=device_only" in l and "platform=DiscreteVRAM" in l for l in log.echo)
    gate = any("[kv_host_tier]" in l and "enabled=true" in l for l in log.echo)
    unchanged = c.get("pinned_nodes_before_hard") == c.get("pinned_nodes_after_hard")
    f = [("legacy_pin", c.get("legacy_pin")), ("legacy_pinned_nodes", c.get("legacy_pinned_nodes")),
         ("hard_pin_default", c.get("hard_pin_default")), ("hard_refused_pinned_nodes_unchanged", str(unchanged).lower()),
         ("invalid_mode_http", c.get("invalid_mode_http")), ("usm_kv_shared_callers", log.usm_shared),
         ("kv_pool_device_only", str(pool).lower()), ("kv_host_tier_on", str(gate).lower())]
    bad = []
    if c.get("legacy_pin") != "pinned" or (c.get("legacy_pinned_nodes") or 0) < 1:
        bad.append("legacy_pin")
    if c.get("hard_pin_default") != "over_budget":
        bad.append("hard_pin_default")
    if not unchanged:
        bad.append("hard_refused_changed_pinned_nodes")
    if c.get("invalid_mode_http") != 400:
        bad.append("invalid_mode_http")
    if log.usm_shared:
        bad.append("usm_kv_shared_callers")
    if not pool:
        bad.append("kv_pool_not_device_only")
    if not gate:
        bad.append("kv_host_tier_off")
    return "CANARY_RESULT", "CANARY", f, bad


def run(rung, log_text, rec, out=sys.stdout):
    log = Log(log_text)
    for l in log.echo:
        print(l, file=out)
    if rung == "canary":
        tag, word, f, bad = verdict_canary(log, rec)
    elif rung == "cheap":
        tag, word, f, bad = verdict_cheap(log, rec)
    else:
        tag, word, f, bad = verdict_scaled(rung, log, rec)
    print(tag + " " + " ".join(f"{k}={v}" for k, v in f) + " ", file=out)
    print(f"{word} PASS" if not bad else f"{word} FAIL {' '.join(bad)}", file=out)
    return not bad


# ----------------------------------------------------------------------------- selftest fixtures
T0 = 1_800_000_000.0


def iso(t):
    return datetime.fromtimestamp(T0 + t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def L(t, body, level="DEBUG", target="laiath_cache::radix"):
    return f"{iso(t)}  {level} {target}: {body}"


def tr(t, tag, frm, to, reason, pin=0):
    return L(t, f'event="radix_tier_transition" path_tag={tag} token_len=1024 from={frm} to={to} reason={reason} pin={pin} bytes=4194304')


def attach(t, h, tag):
    return L(t, f"cache_session_attach handle={h} path_tag={tag} token_len=1024", target="laiath_engine::cache_session_verbs")


def pin(t, h, tag, mode, outcome="pinned"):
    return L(t, f"cache_session_pin handle={h} path_tag={tag} mode={mode} outcome={outcome} token_len=1024", target="laiath_engine::cache_session_verbs")


def rw(t, tag, tier, restore, src):
    return L(t, f'event="restore_wrapper" path_tag={tag} match_tokens=1024 entry_tier={tier} entry_token_len=1024 needs_restore={restore} restore_src={src}',
             target="laiath_engine::state")


def request(session, kind, t0, t1, out="o", pt=1000, ap=100):
    return {"session": session, "kind": kind, "t0": T0 + t0, "t1": T0 + t1, "output": out, "prompt_tokens": pt, "actual_prefill_tokens": ap}


def fixture(rung="scaled", mutate=()):
    """Positive timeline: A soft / B hard (/ C legacy), unpinned C/D (D/E/F), reactive demotes, internal-node demote."""
    full = rung == "full"
    sess = {"A": ("1", "soft"), "B": ("2", "hard")}
    if full:
        sess["C"] = ("3", "legacy")
    uh = {"D": "4", "E": "5", "F": "6"} if full else {"C": "3", "D": "4"}
    tags = {"A": "00000000000000a1", "B": "00000000000000b1", "C": "00000000000000c1"}
    lines = ["2026-01-01T00:00:00.000000Z  INFO laiath_engine_base::shared_kv_backing: [kv_pool] alloc=device_only platform=DiscreteVRAM total_bytes=1342177280",
             "2026-01-01T00:00:00.000000Z  INFO laiath_engine: [kv_host_tier] enabled=true reason=ok budget_bytes=201326592",
             "2026-01-01T00:00:00.000000Z  INFO laiath_engine: [pin_budget] pin_budget_bytes=134217728 hard_pin_budget_bytes=134217728"]
    reqs = []
    t = 10.0
    for n, (h, fl) in sess.items():
        lines += [attach(t + 0.5, h, tags[n]), pin(t + 0.7, h, tags[n], {"soft": "soft", "hard": "hard", "legacy": "legacy"}[fl])]
        reqs.append(request(n, "turn1", t, t + 1.0, out="cold"))
        t += 2
    for n in sess:
        lines.append(rw(t + 0.3, tags[n], "Resident", "false", "none"))
        reqs.append(request(n, "ref", t, t + 1.0, out="cold"))
        t += 2
    for i, (n, h) in enumerate(uh.items()):
        lines += [attach(t + 0.5, h, f"00000000000000d{i}"), attach(t + 20 + i, h, f"00000000000000e{i}")]
        reqs.append(request(n, "turn1", t, t + 1.0, out="cold"))
        t += 2
    lines += [tr(40, tags["A"], "Resident", "HostResident", "reactive_alloc", pin=3),
              tr(41, "00000000000000ff", "Resident", "HostResident", "reactive_alloc"),  # internal (unbound) node
              tr(42, "00000000000000d0", "Resident", "HostResident", "reactive_alloc"),
              tr(43, "00000000000000e0", "Resident", "HostResident", "reactive_alloc")]
    if full:
        lines.append(tr(44, "00000000000000e1", "Resident", "OnDisk", "proactive_reserve"))
    reqs.append(request("D", "pressure", 30, 31))
    dem = {"B": {"pinned_refused": 1, "demoted": 0, "demoted_to_host": 0}, "A": {"pinned_refused": 0, "demoted": 0, "demoted_to_host": 0}}
    if full:
        dem["C"] = {"pinned_refused": 1, "demoted": 0, "demoted_to_host": 0}
    # replays
    t = 80.0
    for n in sess:
        r = request(n, "replay", t, t + 1.0, out="cold")
        if n == "A":
            lines += [rw(t + 0.2, tags["A"], "HostResident", "true", "host"), L(t + 0.4, f"kv_host_restore_ok path_tag={tags['A']} bytes=4194304 n_blocks=16", target="laiath_engine::state"),
                      tr(t + 0.5, tags["A"], "HostResident", "Resident", "restore", pin=3)]
        else:
            lines.append(rw(t + 0.2, tags[n], "Resident", "false", "none"))
        reqs.append(r)
        t += 2
    rec = {"rung": rung, "requests": reqs, "evictions_before": 3, "evictions_after": 9, "pressure": {"outcome": "ok", "turns": 12},
           "sessions": {n: {"handle": h, "flavor": fl, "pin": "pinned", "demote": dem[n]} for n, (h, fl) in sess.items()}}
    for n, h in uh.items():
        rec["sessions"][n] = {"handle": h, "flavor": "unpinned"}
    if "hard_deleted" in mutate:
        lines.append(tr(55, tags["B"], "Resident", "deleted", "evict"))
        lines = [l for l in lines if not (f"path_tag={tags['B']}" in l and "restore_wrapper" in l and iso(82.2) in l)]
        lines.append(rw(82.2, tags["B"], "None", "false", "none"))
    if "hard_missing" in mutate:
        lines = [l for l in lines if not (f"path_tag={tags['B']}" in l and "restore_wrapper" in l and iso(82.2) in l)]
        lines.append(rw(82.2, tags["B"], "None", "false", "none"))
    if "soft_recomputed" in mutate:
        for r in rec["requests"]:
            if r["session"] == "A" and r["kind"] == "replay":
                r["actual_prefill_tokens"] = 1000
    if "ambiguous" in mutate:
        lines.append(attach(60, "4", tags["A"]))
    if "soft_disk" in mutate:
        lines.append(tr(56, tags["A"], "HostResident", "OnDisk", "host_full"))
    # the rungs below reuse the same builder
    return "\n".join(lines), rec


def fixture_cheap(mutate=()):
    tag = "00000000000000c0"
    lines = [attach(10.5, "7", tag), rw(12.2, tag, "Resident", "false", "none"),
             tr(14.3, tag, "Resident", "HostResident", "explicit_demote"),
             rw(16.2, tag, "HostResident", "true", "host"),
             L(16.4, f"kv_host_restore_ok path_tag={tag} bytes=4194304 n_blocks=16", target="laiath_engine::state"),
             tr(16.5, tag, "HostResident", "Resident", "restore")]
    if "no_restore_event" in mutate:
        lines = [l for l in lines if "kv_host_restore_ok" not in l]
    rec = {"rung": "cheap", "sessions": {"S": {"handle": "7"}},
           "requests": [request("S", "turn1", 10, 11, "cold", 1000, 1000), request("S", "ref", 12, 13, "cold", 1000, 100),
                        request("S", "replay", 16, 17, "cold", 1000, 100 if "recompute" not in mutate else 1000)],
           "demote": {"t0": T0 + 14, "t1": T0 + 15, "outcome": "demoted_to_host"}}
    return "\n".join(lines), rec


def fixture_canary(mutate=()):
    lines = ["INFO [kv_pool] alloc=device_only platform=DiscreteVRAM total_bytes=1342177280", "INFO [kv_host_tier] enabled=true reason=ok budget_bytes=201326592",
             "[USM_CALLER] GpuDevice::alloc bytes=64 <- crates/laiath-engine-base/src/model/other.rs:1"]
    if "shared_kv" in mutate:
        lines.append("[USM_CALLER] GpuDevice::alloc bytes=4194304 <- crates/laiath-engine-base/src/model/shared_kv_backing.rs:205")
    rec = {"canary": {"legacy_pin": "pinned", "legacy_pinned_nodes": 1, "hard_pin_default": "over_budget",
                      "pinned_nodes_before_hard": 1, "pinned_nodes_after_hard": 1, "invalid_mode_http": 400}}
    return "\n".join(lines), rec


class _Null:
    def write(self, *_):
        pass


def selftest():
    fails = []

    def expect(name, rung, fx, want):
        text, rec = fx
        got = run(rung, text, rec, out=_Null())
        if got != want:
            fails.append(f"{name}: expected {'PASS' if want else 'FAIL'}")

    for rung in ("scaled", "full"):
        expect(f"{rung} positive (unpinned C/D + internal-node demote)", rung, fixture(rung), True)
        for m in ("hard_deleted", "hard_missing", "soft_recomputed", "ambiguous", "soft_disk"):
            expect(f"{rung} negative {m}", rung, fixture(rung, (m,)), False)
    # positive fixture must report the internal node as internal, not attribute it
    text, rec = fixture("scaled")
    log = Log(text)
    if not [e for e in log.of("tr") if e["path_tag"] not in log.tag2h]:
        fails.append("internal-node demote not counted unbound")
    if log.ambiguous:
        fails.append("positive fixture has ambiguous tags")
    # tolerant parsing: quoted values and Debug payloads
    odd = ('2026-01-01T00:00:00.123456789Z DEBUG laiath_cache::radix: event="radix_tier_transition" path_tag="AB12" token_len=64 '
           'from=Resident to=HostResident { id: HostId(3), bytes: 9 } reason="reactive_alloc" pin=3 bytes=9')
    e = Log(odd).ev[0]
    if not (e["path_tag"] == "ab12" and e["to"] == "HostResident" and e["reason"] == "reactive_alloc"):
        fails.append(f"tolerant parse: {e}")
    expect("cheap positive", "cheap", fixture_cheap(), True)
    expect("cheap negative missing restore event", "cheap", fixture_cheap(("no_restore_event",)), False)
    expect("cheap negative recomputed", "cheap", fixture_cheap(("recompute",)), False)
    expect("canary positive", "canary", fixture_canary(), True)
    expect("canary negative shared kv alloc", "canary", fixture_canary(("shared_kv",)), False)
    if classify_demote({"pinned_refused": 0, "demoted_to_host": 0, "demoted": 0}, True) != "already_host":
        fails.append("classify already_host")
    if fails:
        print("S7V SELFTEST FAIL: " + "; ".join(fails))
        return 1
    print("S7V SELFTEST PASS")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rung", choices=["canary", "cheap", "scaled", "full"])
    ap.add_argument("--log")
    ap.add_argument("--record")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    with open(a.log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    with open(a.record, encoding="utf-8") as f:
        rec = json.load(f)
    return 0 if run(a.rung, text, rec) else 1


if __name__ == "__main__":
    sys.exit(main())
