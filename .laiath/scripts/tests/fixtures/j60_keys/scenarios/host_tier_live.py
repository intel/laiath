#!/usr/bin/env python3
"""HTTP client driver for the #1490 live host-tier cases (V10 canary, V11 cheap, V12 scaled, V13 full).

Drives a running laiath-api (open_session / chat with extras["engine.cache_session"] / pin with and without `mode` /
demote / GET /v1/stats), records every request window (epoch seconds) + outputs + usage into a JSON run record that
s7_verdict.py judges against the server log.  Every declined / no-op path prints its outcome field
(pinned_refused, over_budget, already_host, pressure_insufficient).

  host_tier_live.py <canary|cheap|scaled|full> --base-url URL --server-log LOG --record REC [--max-ctx N] [--max-turns N]
  host_tier_live.py --wait-health URL [--timeout S] [--pid PID]
  host_tier_live.py --selftest        (in-process stub server whose request structs mirror the handler structs)
"""
import argparse
import hashlib
import http.server
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s7_verdict as V  # noqa: E402

TTL_MS = 3600000  # RT-15: longer than the whole V13 run
EXTRA_KEY = "engine.cache_session"


def repo_root():
    d = HERE
    for _ in range(8):
        if os.path.isfile(os.path.join(d, "workloads", "perf-sweep", "prompts.json")):
            return d
        d = os.path.dirname(d)
    raise SystemExit("cannot locate repo root (workloads/perf-sweep/prompts.json)")


def load_prompts():
    root = repo_root()
    with open(os.path.join(root, "workloads", "perf-sweep", "prompts.json"), encoding="utf-8") as f:
        sweep = json.load(f)
    with open(os.path.join(root, "workloads", "prompts", "wl-02-multi-turn-chat.json"), encoding="utf-8") as f:
        turns = [t["user_message"] for t in json.load(f)["turns"]]
    with open(os.path.join(root, "workloads", "prompts", "wl-06-concurrent-pressure.json"), encoding="utf-8") as f:
        filler = json.load(f)["pressure_filler_prompts"]
    return sweep, turns, filler


def call(base, method, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, st = r.read(), r.status
    except urllib.error.HTTPError as e:
        raw, st = e.read(), e.code
    try:
        return st, json.loads(raw)
    except ValueError:
        return st, {"raw": raw.decode("utf-8", "replace")}


class Client:
    def __init__(self, base, model=None):
        self.base, self.lock, self.requests = base, threading.Lock(), []
        self.model = model or self.resolve_model()

    def resolve_model(self):
        st, j = call(self.base, "GET", "/v1/models", timeout=30)
        return j["data"][0]["id"]

    def open_session(self):
        st, j = call(self.base, "POST", "/v1/admin/cache/open_session", {"priority": 0})
        if st != 200 or "handle" not in j:
            raise SystemExit(f"open_session failed http={st} {j}")
        return str(j["handle"])

    def chat(self, name, handle, messages, kind, max_tokens=32):
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": False,
                "extras": {EXTRA_KEY: handle}}
        t0 = time.time()
        st, j = call(self.base, "POST", "/v1/chat/completions", body)
        t1 = time.time()
        if st != 200:
            raise SystemExit(f"chat {name}/{kind} failed http={st} {str(j)[:300]}")
        usage, met = j.get("usage") or {}, j.get("laiath_metrics") or {}
        out = j["choices"][0]["message"].get("content") or ""
        r = {"session": name, "kind": kind, "t0": t0, "t1": t1, "output": out, "prompt_tokens": usage.get("prompt_tokens"),
             "completion_tokens": usage.get("completion_tokens"), "actual_prefill_tokens": met.get("actual_prefill_tokens")}
        with self.lock:
            self.requests.append(r)
        return r

    def pin(self, handle, mode):
        body = {"handle": handle, "ttl_ms": TTL_MS}
        if mode is not None:
            body["mode"] = mode
        st, j = call(self.base, "POST", "/v1/admin/cache/pin", body)
        return st, j.get("outcome", "error" if st >= 400 else "unknown"), j

    def demote(self, handle):
        t0 = time.time()
        st, j = call(self.base, "POST", "/v1/admin/cache/demote", {"handle": handle})
        return st, j, t0, time.time()

    def stats(self):
        st, j = call(self.base, "GET", "/v1/stats", timeout=60)
        rc = (j.get("radix_cache") or {}) if isinstance(j, dict) else {}
        return int(rc.get("evictions", 0)), int(rc.get("pinned_nodes", 0))


def first_turn(prompts, name, size):
    return [{"role": "user", "content": f"Session {name}.\n" + prompts[size]["content"]}]


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- rungs
def run_canary(cl, sweep, args, rec):
    sessions = {}
    for n in ("L", "H"):
        h = cl.open_session()
        msgs = first_turn(sweep, n, "1K")
        cl.chat(n, h, msgs, "turn1")
        sessions[n] = h
    _, n0 = cl.stats()
    st, leg, _ = cl.pin(sessions["L"], None)
    _, n1 = cl.stats()
    say(f"PIN L mode=none http={st} outcome={leg} pinned_nodes={n1}")
    st, hard, _ = cl.pin(sessions["H"], "hard")
    _, n2 = cl.stats()
    say(f"PIN H mode=hard http={st} outcome={hard} pinned_nodes={n2}")
    st_bad, bad, _ = cl.pin(sessions["L"], "bogus")
    say(f"PIN L mode=bogus http={st_bad} outcome={bad}")
    rec["canary"] = {"legacy_pin": leg, "legacy_pinned_nodes": n1, "hard_pin_default": hard,
                     "pinned_nodes_before_hard": n1, "pinned_nodes_after_hard": n2, "invalid_mode_http": st_bad}
    rec["sessions"] = {n: {"handle": h} for n, h in sessions.items()}


def run_cheap(cl, sweep, args, rec):
    h = cl.open_session()
    msgs = first_turn(sweep, "S", "1K")
    cl.chat("S", h, msgs, "turn1")
    cl.chat("S", h, msgs, "ref")
    st, payload, t0, t1 = cl.demote(h)
    outcome = V.classify_demote(payload, False)
    say(f"DEMOTE S http={st} outcome={outcome} raw={json.dumps(payload)}")
    r = cl.chat("S", h, msgs, "replay")
    say(f"REPLAY S reused={V.reused(r)}")
    rec["sessions"] = {"S": {"handle": h}}
    rec["demote"] = {"t0": t0, "t1": t1, "outcome": outcome, "payload": payload}


def pressure_cond(rung, log_path, rec, handles):
    """Stop when A reached a host tier by pressure and the LRU got past B (V12), plus an unpinned SSD spill (V13)."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            log = V.Log(f.read())
    except OSError:
        return False
    S = rec["sessions"]
    soft = next(n for n, s in S.items() if s["flavor"] == "soft")
    _, pinned_a = log.session_tags(S[soft]["handle"])
    reasons = ("reactive_alloc", "proactive_reserve") if rung == "full" else ("reactive_alloc",)
    a = any(e.get("to") == "HostResident" and e.get("reason") in reasons for e in log.of("tr", pinned_a))
    pinned = set()
    last = 0.0
    for n, s in S.items():
        if s["flavor"] in ("soft", "hard", "legacy"):
            pinned |= log.session_tags(s["handle"])[1]
            if s["flavor"] != "soft":
                last = max(last, max(r["t1"] for r in rec["requests"] if r["session"] == n))
    newer = any(e.get("from") in ("Resident", "Backed") and e.get("to") in ("HostResident", "OnDisk", "deleted")
                and e["path_tag"] in log.first_attach and log.first_attach[e["path_tag"]] > last and e["path_tag"] not in pinned
                for e in log.of("tr"))
    disk = rung != "full" or any(e.get("to") == "OnDisk" and e["path_tag"] not in pinned for e in log.of("tr"))
    return a and newer and disk


def run_pressure(cl, rung, sweep, wl02, filler, args, rec, workers):
    stop, turns, lock = threading.Event(), {}, threading.Lock()
    n_total = [0]

    def worker(name):
        h = rec["sessions"][name]["handle"]
        conv = list(rec["sessions"][name]["turn1"])
        total = 0
        roll, k = 0, 0
        while not stop.is_set() and k < args.max_turns:
            k += 1
            excerpt = sweep["1K"]["content"]
            off = (k * 137) % max(1, len(excerpt) - 1600)
            user = f"[{name} turn {k}] {wl02[k % len(wl02)]}\n"
            if filler:
                user += filler[k % len(filler)] + "\n"
            user += "Context excerpt:\n" + excerpt[off:off + 1600]
            add = len(user) // 3 + 64 + 16
            if total + add > args.max_ctx - 1024:  # RT-14: roll over to a fresh conversation
                roll += 1
                conv = first_turn(sweep, f"{name}{roll}", "1K")
            else:
                conv = conv + [{"role": "user", "content": user}]
            r = cl.chat(name, h, conv, "pressure", max_tokens=64)
            conv = conv + [{"role": "assistant", "content": r["output"]}]
            total = (r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0)
            with lock:
                n_total[0] += 1
                tn = n_total[0]
            ev, _ = cl.stats()
            say(f"PRESSURE turn={tn} evictions={ev}")
            if pressure_cond(rung, args.server_log, {**rec, "requests": list(cl.requests)}, None):
                stop.set()
        turns[name] = k

    ths = [threading.Thread(target=worker, args=(n,)) for n in workers]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    ok = pressure_cond(rung, args.server_log, {**rec, "requests": list(cl.requests)}, None)
    rec["pressure"] = {"outcome": "ok" if ok else "pressure_insufficient", "turns": n_total[0]}
    say(f"PRESSURE_DONE outcome={rec['pressure']['outcome']} turns={n_total[0]}")


def run_s7(cl, rung, sweep, wl02, filler, args, rec):
    full = rung == "full"
    size = "2K" if full else "1K"
    flav = [("A", "soft", "soft"), ("B", "hard", "hard")] + ([("C", "legacy", None)] if full else [])
    pressure = ["D", "E", "F"] if full else ["C", "D"]
    S = rec["sessions"] = {}
    for n in [f[0] for f in flav] + pressure:
        S[n] = {"handle": cl.open_session(), "flavor": "unpinned"}
    before, _ = cl.stats()
    for n, fl, mode in flav:  # turn 1, pin right after own turn 1, resident reference replay
        msgs = first_turn(sweep, n, size)
        S[n]["turn1"], S[n]["flavor"] = msgs, fl
        cl.chat(n, S[n]["handle"], msgs, "turn1")
        st, outcome, payload = cl.pin(S[n]["handle"], mode)
        S[n]["pin"] = outcome
        say(f"PIN {n} mode={mode or 'none'} http={st} outcome={outcome}")
        cl.chat(n, S[n]["handle"], msgs, "ref")
    for n in pressure:
        S[n]["turn1"] = first_turn(sweep, n, size)
        cl.chat(n, S[n]["handle"], S[n]["turn1"], "turn1")
    rec["requests"] = cl.requests
    run_pressure(cl, rung, sweep, wl02, filler if full else [], args, rec, pressure)
    after, _ = cl.stats()
    rec["evictions_before"], rec["evictions_after"] = before, after
    say(f"EVICTIONS before={before} after={after}")
    if rec["pressure"]["outcome"] != "ok":
        return
    log = None
    for n in ["B", "A"] + (["C"] if full else []):
        st, payload, _, _ = cl.demote(S[n]["handle"])
        S[n]["demote"] = payload
        if log is None:
            with open(args.server_log, encoding="utf-8", errors="replace") as f:
                log = V.Log(f.read())
        hint = S[n]["flavor"] == "soft" and any(
            e.get("to") == "HostResident" for e in log.of("tr", log.session_tags(S[n]["handle"])[1]))
        say(f"DEMOTE {n} flavor={S[n]['flavor']} http={st} outcome={V.classify_demote(payload, hint)} raw={json.dumps(payload)}")
    for n in S:  # replay every session's exact turn-1 request, sequentially so windows never overlap
        r = cl.chat(n, S[n]["handle"], S[n]["turn1"], "replay")
        ref = next((x for x in cl.requests if x["session"] == n and x["kind"] == "ref"), None)
        say(f"REPLAY {n} reused={V.reused(r)} ref_reused={V.reused(ref)}")


def drive(rung, args):
    sweep, wl02, filler = load_prompts()
    cl = Client(args.base_url, args.model)
    rec = {"rung": rung, "model": cl.model}
    if rung == "canary":
        run_canary(cl, sweep, args, rec)
    elif rung == "cheap":
        run_cheap(cl, sweep, args, rec)
    else:
        run_s7(cl, rung, sweep, wl02, filler, args, rec)
    rec["requests"] = cl.requests
    for s in rec.get("sessions", {}).values():
        s.pop("turn1_unused", None)
    with open(args.record, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    return rec


def wait_health(url, timeout, pid):
    end = time.time() + timeout
    while time.time() < end:
        if pid:
            try:
                os.kill(int(pid), 0)
            except OSError:
                say("HEALTH server process exited")
                return 1
        try:
            st, _ = call(url, "GET", "/health", timeout=5)
            if st == 200:
                say("HEALTH ok")
                return 0
        except (urllib.error.URLError, OSError, ConnectionError):
            pass
        time.sleep(2)
    say("HEALTH timeout")
    return 1


# ----------------------------------------------------------------------------- stub server (selftest)
def fnv(s):
    h = 0xCBF29CE484222325
    for b in s.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


class Stub:
    """Mirrors the handler request structs: OpenSessionRequest{priority,pin_ttl_ms}, PinSessionRequest{handle,ttl_ms,mode},
    HandleOnlyRequest{handle}, ChatCompletionRequest{model,messages,extras: map<string,string>}."""
    MODEL = "stub-model"

    def __init__(self, log_path, cap_blocks, hard_budget, offload):
        self.lock, self.log_path, self.cap, self.hard_budget, self.offload = threading.Lock(), log_path, cap_blocks, hard_budget, offload
        self.entries, self.used, self.evictions, self.clock, self.next_handle, self.disk_flip = {}, 0, 0, 0, 1, 0
        self.log("INFO [kv_pool] alloc=device_only platform=DiscreteVRAM total_bytes=1342177280")
        self.log("INFO [kv_host_tier] enabled=true reason=ok budget_bytes=201326592")
        self.log(f"INFO [pin_budget] pin_budget_bytes=134217728 hard_pin_budget_bytes={hard_budget}")

    def log(self, body):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{ts}  {body}\n")

    def tr(self, tag, frm, to, reason, pin):
        self.log(f'DEBUG laiath_cache::radix: event="radix_tier_transition" path_tag={tag} token_len=64 from={frm} to={to} reason={reason} pin={pin} bytes=4194304')

    def chat(self, body):
        if body.get("model") != self.MODEL:
            return 404, {"error": "model_not_found"}
        extras = body.get("extras") or {}
        if not all(isinstance(v, str) for v in extras.values()):
            return 422, {"error": "extras must be map<string,string>"}
        handle = extras.get(EXTRA_KEY)
        time.sleep(0.03)
        with self.lock:
            msgs = body["messages"]
            tag = fnv(json.dumps(msgs))
            tokens = sum(len(m["content"]) for m in msgs) // 4 + 8
            blocks = tokens // 64 + 1
            self.clock += 1
            e = self.entries.get(tag)
            reused = 0
            if e and e["tier"] == "HostResident":
                self.log(f'DEBUG laiath_engine::state: event="restore_wrapper" path_tag={tag} match_tokens={tokens} entry_tier=HostResident entry_token_len={tokens} needs_restore=true restore_src=host')
                self.log(f"DEBUG laiath_engine::state: kv_host_restore_ok path_tag={tag} bytes=4194304 n_blocks={blocks}")
                self.tr(tag, "HostResident", "Resident", "restore", e["pin"])
                e["tier"] = "Resident"
                self.used += e["blocks"]
                reused = tokens
            elif e and e["tier"] == "Resident":
                self.log(f'DEBUG laiath_engine::state: event="restore_wrapper" path_tag={tag} match_tokens={tokens} entry_tier=Resident entry_token_len={tokens} needs_restore=false restore_src=none')
                reused = tokens
            else:
                if e:  # OnDisk: stub treats as recompute
                    self.entries.pop(tag)
                self.entries[tag] = e = {"handle": handle, "blocks": blocks, "tier": "Resident", "pin": 0, "pinmode": None, "last": 0}
                self.used += blocks
            e["last"] = self.clock
            while self.used > self.cap:
                cand = [(v["last"], t) for t, v in self.entries.items() if v["tier"] == "Resident" and v["pinmode"] in (None, "soft") and t != tag]
                if not cand:
                    break
                _, t = min(cand)
                v = self.entries[t]
                self.evictions += 1
                self.used -= v["blocks"]
                self.disk_flip += 1
                if self.offload and v["pinmode"] is None and self.disk_flip % 2 == 0:
                    v["tier"] = "OnDisk"
                    self.tr(t, "Resident", "OnDisk", "proactive_reserve", 0)
                else:
                    v["tier"] = "HostResident"
                    self.tr(t, "Resident", "HostResident", "reactive_alloc", v["pin"])
            if handle:
                self.log(f"INFO laiath_engine::cache_session_verbs: cache_session_attach handle={handle} path_tag={tag} token_len={tokens}")
            out = "out-" + hashlib.sha1(json.dumps(msgs).encode()).hexdigest()[:8]
        time.sleep(0.03)
        return 200, {"choices": [{"message": {"content": out}}], "usage": {"prompt_tokens": tokens, "completion_tokens": 8},
                     "laiath_metrics": {"actual_prefill_tokens": tokens - reused}}

    def admin(self, verb, body):
        def only(allowed, required):
            return set(body) <= allowed and required <= set(body)
        with self.lock:
            if verb == "open_session":
                if not only({"priority", "pin_ttl_ms"}, set()):
                    return 422, {"error": "unknown field"}
                h, self.next_handle = self.next_handle, self.next_handle + 1
                return 200, {"verb": "open_cache_session", "outcome": "opened", "handle": str(h)}
            if verb == "pin":
                if not only({"handle", "ttl_ms", "mode"}, {"handle"}) or not isinstance(body["handle"], str):
                    return 422, {"error": "bad PinSessionRequest"}
                mode = body.get("mode")
                if mode not in (None, "soft", "hard"):
                    return 400, {"error": "mode must be soft|hard"}
                if mode == "hard" and self.hard_budget == 0:
                    return 409, {"verb": "pin_session", "outcome": "over_budget", "requested": 1, "pinned": 0, "budget": 0, "handle": body["handle"]}
                n = 0
                for t, v in self.entries.items():
                    if v["handle"] == body["handle"] and v["pinmode"] is None:
                        v["pinmode"] = mode or "legacy"
                        v["pin"] = 3 if mode == "soft" else 2
                        n += 1
                        self.log(f"INFO laiath_engine::cache_session_verbs: cache_session_pin handle={body['handle']} path_tag={t} mode={mode or 'legacy'} outcome=pinned token_len=64")
                return 200, {"verb": "pin_session", "outcome": "pinned", "pinned": n, "handle": body["handle"]}
            if verb == "demote":
                if not only({"handle"}, {"handle"}) or not isinstance(body["handle"], str):
                    return 422, {"error": "bad HandleOnlyRequest"}
                to_host = refused = 0
                for t, v in self.entries.items():
                    if v["handle"] != body["handle"]:
                        continue
                    if v["pinmode"] in ("hard", "legacy"):
                        refused += 1
                    elif v["tier"] == "Resident":
                        v["tier"] = "HostResident"
                        self.used -= v["blocks"]
                        self.tr(t, "Resident", "HostResident", "explicit_demote", v["pin"])
                        to_host += 1
                return 200, {"verb": "demote_session", "outcome": "ok", "demoted": 0, "demoted_to_host": to_host, "pinned_refused": refused,
                             "declined": 0, "no_offload": 0, "handle": body["handle"]}
        return 404, {"error": "no route"}

    def stats(self):
        with self.lock:
            return {"radix_cache": {"evictions": self.evictions, "pinned_nodes": sum(1 for v in self.entries.values() if v["pinmode"])}}


def serve_stub(stub):
    class H(http.server.BaseHTTPRequestHandler):
        def _send(self, st, obj):
            data = json.dumps(obj).encode()
            self.send_response(st)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {})
            elif self.path == "/v1/models":
                self._send(200, {"data": [{"id": Stub.MODEL}]})
            elif self.path == "/v1/stats":
                self._send(200, stub.stats())
            else:
                self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/v1/chat/completions":
                st, j = stub.chat(body)
            elif self.path.startswith("/v1/admin/cache/"):
                st, j = stub.admin(self.path.rsplit("/", 1)[1].replace("open_session", "open_session"), body)
            else:
                st, j = 404, {}
            self._send(st, j)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def selftest():
    fails = []
    tmp = tempfile.mkdtemp(prefix="htl_selftest_")

    def case(rung, cap, hard_budget, offload, max_turns=40, expect_pass=True):
        log, recp = os.path.join(tmp, f"{rung}-{cap}.log"), os.path.join(tmp, f"{rung}-{cap}.json")
        stub = Stub(log, cap, hard_budget, offload)
        srv = serve_stub(stub)
        a = argparse.Namespace(base_url=f"http://127.0.0.1:{srv.server_address[1]}", model=None, server_log=log, record=recp,
                               max_ctx=8192, max_turns=max_turns)
        try:
            rec = drive(rung, a)
            with open(log, encoding="utf-8") as f:
                ok = V.run(rung, f.read(), rec, out=open(os.devnull, "w"))
        except SystemExit as e:
            ok, rec = False, {}
            fails.append(f"{rung}: driver aborted: {e}")
        finally:
            srv.shutdown()
        if ok != expect_pass:
            fails.append(f"{rung} cap={cap}: verdict {'PASS' if ok else 'FAIL'} (expected {'PASS' if expect_pass else 'FAIL'})")
        return rec

    rec = case("canary", 10_000, 0, False)
    if rec and rec["canary"]["invalid_mode_http"] != 400:
        fails.append("canary: bad mode not 400")
    case("cheap", 10_000, 0, False)
    case("scaled", 160, 1 << 27, False)
    case("full", 160, 1 << 28, True)
    rec = case("scaled", 10_000, 1 << 27, False, max_turns=4, expect_pass=False)  # no pressure -> pressure_insufficient
    if rec and rec.get("pressure", {}).get("outcome") != "pressure_insufficient":
        fails.append("no-pressure run did not report pressure_insufficient")
    # hard pin refused when the operator budget is 0 (fail closed) must not let S7 pass
    case("scaled", 160, 0, False, expect_pass=False)
    if fails:
        print("LIVE SELFTEST (driver) FAIL: " + "; ".join(fails))
        return 1
    print("LIVE DRIVER SELFTEST PASS")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rung", nargs="?", choices=["canary", "cheap", "scaled", "full"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--wait-health")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--pid")
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--server-log")
    ap.add_argument("--record")
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--max-turns", type=int, default=40)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.wait_health:
        return wait_health(a.wait_health, a.timeout, a.pid)
    if not (a.rung and a.base_url and a.server_log and a.record):
        ap.error("rung, --base-url, --server-log, --record are required")
    drive(a.rung, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
