#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bonsai 27B MTP lossless driver (task 12-10-bonsai27b-mtp-enable, WP-VS1q1; contract C-MTPL).

Per-case copy of test_bonsai_mtp_lossless.py for V08 (validation-testset "copy, do not edit, a shared driver"):
only the stop mode differs: case ids stop_eos1/2, stop_str, stop_len and the think_budget prompt (plan.md RT-7).

Boots laiath-api twice, one after the other: the MTP arm (default argv) and the AR arm (same argv + `--no-mtp`),
sends the same greedy requests to both and compares text / finish_reason / tool_calls. Prints `MTPL ...` lines; the
last line is `MTPL PASS mode=<m>` or `MTPL FAIL mode=<m> reason=<r>`; exit 0 only on PASS, 3 on NOT_RUN.

    python test_bonsai_mtp_stop.py --mode canary|solo|long|fallback|concurrent|stop|stream|toolcall \
        --gguf G --out DIR [--max-ctx N] [--pool-blocks N] [--port P] [--exe laiath-api] [--rot-verify batched|seq]
    python test_bonsai_mtp_stop.py --selftest

Order of the arms: MTP first, then AR; the `long` mode runs AR first, because its 4-turn chat replays the AR arm's
assistant turns identically to both arms. Every loop here is bounded by a list length or a counter; the only wall-clock
bound is the 900 s readiness timeout (validation-testset s5a).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "workloads" / "modelenable"))
from server_echo import echo_phase, echo_server_argv, server_env, wait_ready  # noqa: E402
import me_client  # noqa: E402  (n-gram loop detector, read-only reuse)

MODES = ("canary", "solo", "long", "fallback", "concurrent", "stop", "stream", "toolcall")
DRAFTING_MODES = ("canary", "solo", "long", "stop", "stream", "toolcall")
DEFAULT_EXE = REPO_ROOT / "laiath" / "target" / "release" / ("laiath-api.exe" if os.name == "nt" else "laiath-api")
DEFAULT_PORT = 18097
READY_TIMEOUT_S = 900
POS0_FLOOR = 0.10
LEAK_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>")
FINISH_ENUM = {"stop", "length", "tool_calls"}
ECHO_PREFIX = "MTP batched spec skipped: Hadamard-rotated model"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
RV_RE = re.compile(r"\[LAIATH\] rotated verify route=(\S+) reason=(.*)$")
CNT_RE = re.compile(r"\[LAIATH\] rotated verify counts batched=(-?\d+) seq=(-?\d+)")
SITE_RE = re.compile(re.escape(ECHO_PREFIX) + r"\s+site=([a-z0-9_.]+)")
EMBED_RE = re.compile(r"\[LAIATH\] mtp draft embed path=(device|host) dtype=143")


# --------------------------------------------------------------------------
# Pure helpers (selftested without a server)
# --------------------------------------------------------------------------
def first_diff(a: str, b: str):
    """None when equal, else (offset, a[off:off+80], b[off:off+80])."""
    if a == b:
        return None
    n = min(len(a), len(b))
    off = next((i for i in range(n) if a[i] != b[i]), n)
    return (off, a[off:off + 80], b[off:off + 80])


def pooled_accept(rows):
    """rows: iterable of feature dicts of the MTP arm. -> (pos0, pos1, drafted, cycles, s0, s1).
    pos0 = sum step0_survived / sum m5_cycles; pos1 = sum step1_survived / sum m5_cycles (same denominator)."""
    cycles = s0 = s1 = drafted = 0
    for f in rows:
        cycles += f.get("m5_cycles") or 0
        s0 += f.get("m5_mtp_step0_survived") or 0
        s1 += f.get("m5_mtp_step1_survived") or 0
        drafted += f.get("m5_mtp_drafted") or 0
    pos0 = s0 / cycles if cycles else 0.0
    pos1 = s1 / cycles if cycles else 0.0
    return pos0, pos1, drafted, cycles, s0, s1


def branches_ok(cycles: int, s0: int, s1: int) -> bool:
    return cycles > s0 > s1 > 0


def parse_log(text: str) -> dict:
    """Facts of one MTP-arm server log (C-ECHO, C-ECHO-RV, C-K143M, C-K143G)."""
    out = {"head_skipped": False, "route": "none", "route_echo": [], "counts": (-1, -1), "k1m_firing": 0,
           "k1m_fallback": 0, "embed_device": 0, "embed_host": 0, "sites": [], "batched_failed": 0, "memtrace": None,
           "head_present": 0, "fb_disabled": 0, "fb_grammar": 0, "lp_warn": 0}
    for raw in text.splitlines():
        ln = ANSI_RE.sub("", raw)
        if "MTP head skipped" in ln:
            out["head_skipped"] = True
        if "MTP head loaded on Hadamard-rotated trunk" in ln:
            out["head_present"] = 1
        if "event=mtp_not_used_ar_fallback" in ln:
            if "reason=request_disabled_mtp" in ln:
                out["fb_disabled"] += 1
            if "reason=needs_grammar" in ln:
                out["fb_grammar"] += 1
        if "logprobs requested but MTP is active" in ln:
            out["lp_warn"] += 1
        m = RV_RE.search(ln)
        if m:
            echo = (m.group(1), m.group(2).strip())
            if out["route"] == "none":
                out["route"] = echo[0]
            if echo not in out["route_echo"]:
                out["route_echo"].append(echo)
        m = CNT_RE.search(ln)
        if m:  # the LAST counts line wins
            out["counts"] = (int(m.group(1)), int(m.group(2)))
        if "[dispatch] ptq1_0 k1m FIRING" in ln:
            out["k1m_firing"] = 1
        if "[LAIATH] ptq1_0 k1m rc=" in ln:
            out["k1m_fallback"] = 1
        m = EMBED_RE.search(ln)
        if m:
            out["embed_" + m.group(1)] = 1
        m = SITE_RE.search(ln)
        if m and m.group(1) not in out["sites"]:
            out["sites"].append(m.group(1))
        if "[LAIATH] MTP batched" in ln and ECHO_PREFIX not in ln:
            out["batched_failed"] = 1
        if out["memtrace"] is None and "session_cache.gdn_pertok" in ln:
            out["memtrace"] = ln.strip()
    return out


def counts_ok(expected: str, batched: int, seq: int) -> bool:
    if expected == "batched":
        return batched > 0 and seq == 0
    return batched == 0 and seq > 0


def tail_after_tool_call(content: str) -> str:
    """Raw content after the last `</tool_call>` ('' when there is none)."""
    i = content.rfind("</tool_call>")
    return "" if i < 0 else content[i + len("</tool_call>"):].strip()


def leak_markers(content: str) -> int:
    return sum(1 for m in LEAK_MARKERS if m in (content or ""))


def verdict(mode: str, s: dict):
    """(ok, reason) of a mode from the in-memory summary `s` (see `summarize`)."""
    if s.get("skips", 0):
        return False, f"skips={s['skips']}"
    if s.get("equal_fail"):
        return False, "not-equal:" + ",".join(s["equal_fail"])
    if s.get("markers", 0) or s.get("loops", 0):
        return False, f"markers={s.get('markers', 0)} loops={s.get('loops', 0)}"
    if mode == "canary":
        if not s.get("head_loaded"):
            return False, "head_loaded=0"
        if s.get("pos0", 0.0) < POS0_FLOOR:
            return False, f"pos0={s.get('pos0', 0.0):.3f}<{POS0_FLOOR}"
    if mode == "solo":
        c, a, b = s.get("branches", (0, 0, 0))
        if not branches_ok(c, a, b):
            return False, f"branches cycles={c} s0={a} s1={b}"
    if mode == "fallback":
        if s.get("fb_ok", (0, 1))[0] != s.get("fb_ok", (0, 1))[1]:
            return False, "fallback-drafted"
        if s.get("fb_head") != 1:
            return False, "head-absent"
        if s.get("fb_disabled") != 3 or s.get("fb_grammar") != 1:
            return False, f"fallback-events disabled={s.get('fb_disabled')} grammar={s.get('fb_grammar')}"
        if not (s.get("lp_drafted") or 0) > 0:
            return False, "lp-not-drafted"
        if s.get("lp_logprobs") != "absent":
            return False, "lp-logprobs-present"
        if (s.get("lp_warn") or 0) < 1:
            return False, "lp-warn-missing"
    if mode == "concurrent":
        if not s.get("sites"):
            return False, "echo-sites=none"
        if s.get("batched_failed"):
            return False, "batched_failed=1"
        if not s.get("overlap"):
            return False, "overlap=false"
        if s.get("concurrent_equal", 0) != 2:
            return False, f"concurrent-equal={s.get('concurrent_equal', 0)}/2"
    if mode == "stop" and s.get("stop_bad"):
        return False, "stop:" + ",".join(s["stop_bad"])
    if mode == "stream":
        n = s.get("stream_n", 0)
        if s.get("stream_eq", 0) != n or s.get("stream_fin", 0) != n or n == 0:
            return False, f"stream eq={s.get('stream_eq', 0)}/{n} fin={s.get('stream_fin', 0)}/{n}"
    if mode == "toolcall":
        n = s.get("tool_n", 0)
        if s.get("tool_eq", 0) != n or s.get("tool_tail", 0) != n or n == 0:
            return False, f"toolcall eq={s.get('tool_eq', 0)}/{n} tail={s.get('tool_tail', 0)}/{n}"
        if s.get("tool_finish", 0) != n:
            return False, "toolcall-finish"
    if mode in DRAFTING_MODES:
        if s.get("route") != s.get("expected"):
            return False, f"route={s.get('route')} expected={s.get('expected')}"
        b, q = s.get("counts", (-1, -1))
        if not counts_ok(s.get("expected", "batched"), b, q):
            return False, f"route_counts batched={b} seq={q} expected={s.get('expected')}"
        if s.get("k1m_fallback"):
            return False, "k1m fallback=1"
        if s.get("embed_host"):
            return False, "embed path_host=1"
    return True, "ok"


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
def _u(text):
    return [{"role": "user", "content": text}]


SOLO = [
    ("prose", _u("Write a short paragraph about why the sky is blue."), False),
    ("code", _u("Write a Python function that returns the n-th Fibonacci number, with a docstring."), False),
    ("math", _u("What is 17 * 23 + 144 / 12? Show the steps briefly."), False),
    ("list", _u("List five common household chemicals and one safety tip for each."), False),
    ("json", _u("Output a JSON object describing a book with title, author, year and tags."), False),
    ("chinese", _u("请用中文简要介绍一下长城的历史。"), False),
    ("thinking", _u("How many prime numbers are there below 30? Explain briefly."), True),
    ("chat2", [{"role": "user", "content": "My name is Mira and I like hiking."},
               {"role": "assistant", "content": "Nice to meet you, Mira! Hiking is a great hobby."},
               {"role": "user", "content": "Suggest two trail snacks for me, using my name."}], False),
]
CHAT_USERS = ["Hi, I am planning a trip to Japan in spring.", "Which cities should I visit in a week?",
              "Give me one food to try in each of those cities.", "Summarize the plan in two sentences."]
STOP_A = ["Reply with exactly one word: the capital of France.", "What is 2+2? Answer with just the number."]
STOP_B = ("Write the digits 1 to 20 separated by single spaces, nothing else.", ["8"])
STOP_C = "Write a long story about a dragon and a knight."
# think_budget (plan.md RT-7): thinking on with a small integer budget (`engine.thinking_budget`, laiath-api engine.rs);
# the forced think-close must give the same text and finish_reason on both arms.
THINK_BUDGET = ("How many prime numbers are there below 30? Explain briefly.", 16)
STOP_IDS = ("stop_eos1", "stop_eos2", "stop_str", "stop_len", "think_budget")
GRAMMAR = {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": {
    "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"], "additionalProperties": False}}}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "add", "description": "Add two integers",
     "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"]}}},
]
TOOL_PROMPTS = ["What is the weather in Paris right now?", "Use the tool to add 17 and 25."]


def needle_prompt() -> str:
    """~7K-token prompt: numbered log lines with one passphrase line in the middle."""
    lines = [f"Log entry {i:04d}: sensor {i * 7 % 97} reported value {i * 13 % 1000} units at station "
             f"{chr(65 + i % 26)}." for i in range(330)]
    lines[165] = "Log entry 0165: the secret passphrase is amber-falcon-4721, remember it."
    return "\n".join(lines) + "\n\nQuestion: what is the secret passphrase mentioned in the log? Answer in one sentence."


def spec(sid, messages, max_tokens, thinking=False, **kw):
    d = {"id": sid, "messages": messages, "max_tokens": max_tokens, "thinking": thinking, "stream": False,
         "extras": {}, "stop": None, "tools": None, "response_format": None, "arms": "both", "cmp": None,
         "logprobs": None, "top_logprobs": None}
    d.update(kw)
    return d


def specs_for(mode: str) -> list:
    """Request specs of a mode (the `long` chat turns are dynamic, see `exec_arm`)."""
    if mode == "canary":
        return [spec("canary", SOLO[0][1], 64)]
    if mode == "solo":
        return [spec(f"s{i + 1}", m, 256, th) for i, (_, m, th) in enumerate(SOLO)]
    if mode == "long":
        return [spec("needle", _u(needle_prompt()), 96)]
    if mode == "fallback":
        out = [spec(f"f{i + 1}", SOLO[i][1], 256, extras={"engine.disable_mtp": "1"}) for i in range(3)]
        out.append(spec("fg", _u("Give a person with a name and an age as JSON."), 96, response_format=GRAMMAR))
        out.append(spec("lp", SOLO[0][1], 256, arms="mtp", cmp="f1", logprobs=True, top_logprobs=5))
        return out
    if mode == "concurrent":
        return [spec("c1", SOLO[0][1], 256, group="conc"), spec("c2", SOLO[1][1], 256, group="conc")]
    if mode == "stop":
        out = [spec(f"stop_eos{i + 1}", _u(p), 40) for i, p in enumerate(STOP_A)]
        out.append(spec("stop_str", _u(STOP_B[0]), 96, stop=STOP_B[1]))
        out.append(spec("stop_len", _u(STOP_C), 7))
        out.append(spec("think_budget", _u(THINK_BUDGET[0]), 128, thinking=THINK_BUDGET[1]))
        return out
    if mode == "stream":
        out = [spec(f"ns{i + 1}", SOLO[i][1], 256) for i in range(4)]
        out += [spec(f"st{i + 1}", SOLO[i][1], 256, stream=True, arms="mtp", cmp=f"ns{i + 1}") for i in range(4)]
        return out
    if mode == "toolcall":
        return [spec(f"tool{i + 1}", _u(p), 128, tools=TOOLS) for i, p in enumerate(TOOL_PROMPTS)]
    raise ValueError(mode)


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def _norm_args(a):
    if isinstance(a, str):
        try:
            return json.dumps(json.loads(a), sort_keys=True)
        except ValueError:
            return a
    return json.dumps(a, sort_keys=True)


def _feats(obj):
    f = (obj or {}).get("laiath_metrics", {}).get("features", {})
    if isinstance(f, str):
        try:
            f = json.loads(f)
        except ValueError:
            f = {}
    return f if isinstance(f, dict) else {}


def thinking_field(v):
    """Request `thinking`: an int (not bool) is a reasoning-token budget, anything else a bool."""
    return v if isinstance(v, int) and not isinstance(v, bool) else bool(v)


def post(sess, base, model, sp, stream=None):
    """One chat request. -> result dict (skip is None, 'http-<code>', 'timeout' or 'empty')."""
    import requests
    stream = sp["stream"] if stream is None else stream
    body = {"model": model, "messages": sp["messages"], "max_tokens": sp["max_tokens"], "temperature": 0.0,
            "top_k": 1, "stream": stream, "thinking": thinking_field(sp["thinking"]), "extras": dict(sp["extras"])}
    for k in ("stop", "tools", "response_format"):
        if sp.get(k):
            body[k] = sp[k]
    if sp.get("logprobs"):
        body["logprobs"] = True
    if sp.get("top_logprobs"):
        body["top_logprobs"] = sp["top_logprobs"]
    if stream:
        body["stream_options"] = {"include_usage": True}
    res = {"id": sp["id"], "skip": None, "logprobs_present": 0, "content": "", "reasoning": "", "finish": None, "tools": [], "feats": {},
           "tok_s": 0.0, "ntok": 0, "t_first": None, "t_last": None}
    t0 = time.time()
    try:
        r = sess.post(f"{base}/v1/chat/completions", json=body, timeout=1800, stream=stream)
        if r.status_code != 200:
            res["skip"] = f"http-{r.status_code}"
            return res
        if not stream:
            d = r.json()
            ch = d["choices"][0]
            msg = ch.get("message", {})
            res["content"] = msg.get("content") or ""
            res["reasoning"] = msg.get("reasoning_content") or msg.get("reasoning") or ""
            res["finish"] = ch.get("finish_reason")
            res["logprobs_present"] = int(ch.get("logprobs") is not None)
            res["tools"] = [(t["function"]["name"], _norm_args(t["function"].get("arguments")))
                            for t in (msg.get("tool_calls") or [])]
            res["feats"] = _feats(d)
            res["ntok"] = (d.get("usage") or {}).get("completion_tokens", 0)
        else:
            calls, nchunk = {}, 0
            for raw in r.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                payload = raw[5:].strip()
                if payload == "[DONE]":
                    break
                d = json.loads(payload)
                if d.get("usage"):
                    res["ntok"] = d["usage"].get("completion_tokens", 0)
                if d.get("laiath_metrics"):
                    res["feats"] = _feats(d)
                for ch in d.get("choices") or []:
                    dl = ch.get("delta") or {}
                    piece = dl.get("content") or ""
                    if piece:
                        now = time.time()
                        res["t_first"] = res["t_first"] or now
                        res["t_last"] = now
                        res["content"] += piece
                        nchunk += 1
                    res["reasoning"] += dl.get("reasoning_content") or dl.get("reasoning") or ""
                    for tc in dl.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), ["", ""])
                        fn = tc.get("function") or {}
                        c[0] += fn.get("name") or ""
                        c[1] += fn.get("arguments") or ""
                    if ch.get("finish_reason"):
                        res["finish"] = ch["finish_reason"]
            res["tools"] = [(c[0], _norm_args(c[1])) for _, c in sorted(calls.items())]
            res["ntok"] = res["ntok"] or nchunk
    except requests.exceptions.Timeout:
        res["skip"] = "timeout"
        return res
    except Exception as e:  # connection reset etc.: a skipped request fails the case
        res["skip"] = f"http-{type(e).__name__}"
        return res
    dt = max(time.time() - t0, 1e-6)
    res["tok_s"] = res["ntok"] / dt
    if not (res["content"] or res["reasoning"] or res["tools"]):
        res["skip"] = "empty"
    return res


def full_text(r) -> str:
    return (r["reasoning"] + "\n<<CONTENT>>\n" + r["content"]) if r["reasoning"] else r["content"]


# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------
class Server:
    def __init__(self, arm, argv, env, log_path):
        self.arm, self.argv, self.env, self.log_path = arm, argv, env, log_path
        self.proc = None
        self.pump = None

    def start(self):
        echo_server_argv(self.argv)
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        self.logf = open(self.log_path, "wb")
        self.proc = subprocess.Popen(self.argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self.env, **kw)
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        for line in iter(self.proc.stdout.readline, b""):
            self.logf.write(line)
            self.logf.flush()
            sys.stdout.write(f"[{self.arm}] " + line.decode("utf-8", errors="replace"))
            sys.stdout.flush()

    def stop(self):
        """Graceful signal first (the engine prints its counts at drop), then kill after 30 s."""
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=60)
                except Exception:
                    pass
        if self.pump is not None:
            self.pump.join(timeout=30)
        self.logf.close()

    def log_text(self) -> str:
        return Path(self.log_path).read_text(encoding="utf-8", errors="replace")


class NotReady(Exception):
    pass


def build_argv(exe, gguf, port, max_ctx, max_conc, pool_blocks, no_mtp):
    argv = [str(exe), "--gguf", str(gguf), "--port", str(port), "--max-concurrent", str(max_conc),
            "--max-ctx", str(max_ctx)]
    if pool_blocks:
        argv += ["--pool-blocks", str(pool_blocks)]
    if no_mtp:
        argv.append("--no-mtp")
    return argv


def gpu_free_mb():
    try:
        out = subprocess.run([sys.executable, str(REPO_ROOT / ".laiath" / "scripts" / "gpu_free_mem.py")],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    m = re.search(r"^MEM 0 .*?free=(\d+)", out, re.M)
    return int(m.group(1)) // (1024 * 1024) if m else None


def exec_arm(arm, args, ctx):
    """Boot one server, run the mode's requests, stop it. -> (results dict id -> result, log text)."""
    import requests
    out = Path(args.out) / arm
    out.mkdir(parents=True, exist_ok=True)
    conc = 2 if args.mode == "concurrent" else 1
    argv = build_argv(args.exe, args.gguf, args.port, args.max_ctx, conc, args.pool_blocks, arm == "ar")
    env = server_env(args.exe, {**os.environ, "NO_PROXY": "127.0.0.1,localhost"})
    env.pop("LAIATH_ROT_VERIFY_SEQ", None)
    if arm == "mtp":
        env["LAIATH_DBG_DISPATCH"] = "1"
        if args.rot_verify == "seq":
            env["LAIATH_ROT_VERIFY_SEQ"] = "1"
    srv = Server(arm, argv, env, out / "server.log")
    base = f"http://127.0.0.1:{args.port}"
    results = {}
    t0 = time.time()
    srv.start()
    try:
        if not wait_ready(base, srv.proc, timeout=READY_TIMEOUT_S):
            raise NotReady(f"{arm} server not ready")
        echo_phase(f"ready_{arm}", time.time() - t0)
        sess = requests.Session()
        sess.trust_env = False
        model = sess.get(f"{base}/v1/models", timeout=30).json()["data"][0]["id"]
        specs = specs_for(args.mode)
        group = []
        for sp in specs:
            if sp["arms"] == "mtp" and arm != "mtp":
                continue
            if sp.get("group") and arm == "mtp":
                group.append(sp)
                continue
            results[sp["id"]] = post(sess, base, model, sp)
        if group:
            thr = []
            for sp in group:
                t = threading.Thread(target=lambda s=sp: results.__setitem__(s["id"], post(sess, base, model, s, stream=True)))
                thr.append(t)
            for t in thr:
                t.start()
            for t in thr:
                t.join()
        if args.mode == "long":
            hist = ctx.setdefault("hist", [])
            msgs = []
            for k, user in enumerate(CHAT_USERS):
                msgs = msgs + [{"role": "user", "content": user}]
                r = post(sess, base, model, spec(f"chat{k + 1}", msgs, 128))
                results[f"chat{k + 1}"] = r
                if arm == "ar":
                    hist.append(r["content"])
                reply = hist[k] if k < len(hist) else r["content"]
                msgs = msgs + [{"role": "assistant", "content": reply}]
    finally:
        srv.stop()
    return results, srv.log_text()


# --------------------------------------------------------------------------
# Mode run + report
# --------------------------------------------------------------------------
def fv(f, k):
    v = f.get(k)
    return "none" if v is None else v


def case_line(cid, arm, r):
    f = r["feats"]
    return (f"MTPL case={cid} arm={arm} drafted={fv(f, 'm5_mtp_drafted')} accepted={fv(f, 'm5_mtp_accepted')} "
            f"s0={fv(f, 'm5_mtp_step0_survived')} s1={fv(f, 'm5_mtp_step1_survived')} tok_s={r['tok_s']:.2f}")


def compare(cid, a, b):
    """(ok, line) of MTP result `a` vs AR result `b`."""
    d = first_diff(full_text(a), full_text(b))
    ok = d is None and a["finish"] == b["finish"] and a["tools"] == b["tools"]
    line = f"MTPL equal case={cid} ok={'true' if ok else 'false'} first_diff={'none' if d is None else d[0]}"
    if not ok:
        line += f" mtp={(d[1] if d else '')!r} ar={(d[2] if d else '')!r} finish={a['finish']}/{b['finish']}"
        if a["tools"] != b["tools"]:
            line += f" tools={a['tools']}/{b['tools']}"
    return ok, line


def summarize(args, res, logs):
    """Print the MTPL lines and build the verdict summary."""
    mode, mtp, ar = args.mode, res["mtp"], res["ar"]
    log = parse_log(logs["mtp"])
    s = {"skips": 0, "equal_fail": [], "markers": 0, "loops": 0, "expected": args.rot_verify}
    for arm in ("mtp", "ar"):
        for cid, r in res[arm].items():
            print(case_line(cid, arm, r))
            if r["skip"]:
                s["skips"] += 1
                print(f"MTPL skip case={cid} reason={r['skip']}")
    mtp_pairs = {}
    for cid, r in mtp.items():
        peer = next((sp["cmp"] for sp in specs_for(mode) if sp["id"] == cid and sp["cmp"]), cid)
        if peer in ar and not r["skip"] and not ar[peer]["skip"]:
            ok, line = compare(cid, r, ar[peer])
            print(line)
            if not ok:
                s["equal_fail"].append(cid)
            mtp_pairs[cid] = ok
        elif peer in ar:
            s["equal_fail"].append(cid)
    for cid, r in list(mtp.items()) + list(ar.items()):
        if cid in ("fg",) or r["skip"]:
            continue
        s["markers"] += leak_markers(r["content"])
        s["loops"] += int(me_client.ngram_loop(r["content"]))
    pos0, pos1, drafted, cycles, s0, s1 = pooled_accept(r["feats"] for r in mtp.values())
    print(f"MTPL accept pos0={pos0:.4f} pos1={pos1:.4f} drafted={drafted}")
    s["pos0"] = pos0
    s["head_loaded"] = int((not log["head_skipped"]) and drafted > 0)
    print(f"MTPL head_loaded={s['head_loaded']}")
    print(f"MTPL markers={s['markers']} loops={s['loops']}")
    s["route"] = log["route"]
    print(f"MTPL route={log['route']} expected={args.rot_verify}")
    for route, reason in log["route_echo"]:
        print(f"MTPL route_echo route={route} reason={reason}")
    s["counts"] = log["counts"]
    print(f"MTPL route_counts batched={log['counts'][0]} seq={log['counts'][1]}")
    s["k1m_fallback"], s["embed_host"] = log["k1m_fallback"], log["embed_host"]
    print(f"MTPL k1m firing={log['k1m_firing']} fallback={log['k1m_fallback']}")
    print(f"MTPL embed path_device={log['embed_device']} path_host={log['embed_host']}")
    if mode == "long":
        print(f"MTPL pool memtrace={log['memtrace'] or 'absent'}")
    if mode == "solo":
        s["branches"] = (cycles, s0, s1)
        print(f"MTPL branches ok={'true' if branches_ok(cycles, s0, s1) else 'false'} cycles={cycles} s0={s0} s1={s1}")
        sm = sum(r["ntok"] / r["tok_s"] for r in mtp.values() if r["tok_s"] > 0)
        sa = sum(r["ntok"] / r["tok_s"] for r in ar.values() if r["tok_s"] > 0)
        mt = sum(r["ntok"] for r in mtp.values()) / sm if sm else 0.0
        at = sum(r["ntok"] for r in ar.values()) / sa if sa else 0.0
        print(f"MTPL speedup mtp_tok_s={mt:.2f} ar_tok_s={at:.2f} ratio={(mt / at if at else 0.0):.3f}")
    if mode == "fallback":
        nd = 0
        fb_ids = ("f1", "f2", "f3", "fg")
        for cid in fb_ids:
            ft = mtp[cid]["feats"] if cid in mtp else {}
            dr, cy = ft.get("m5_mtp_drafted"), ft.get("m5_cycles")
            ok = dr in (0, None) and cy in (0, None)
            nd += int(ok)
            print(f"MTPL fallback case={cid} drafted={'none' if dr is None else dr} "
                  f"cycles={'none' if cy is None else cy} ok={'true' if ok else 'false'}")
        s["fb_ok"] = (nd, len(fb_ids))
        print(f"MTPL fallback no_draft={nd}/{len(fb_ids)}")
        s["fb_head"] = int(log["head_present"] == 1 and not log["head_skipped"])
        s["fb_disabled"], s["fb_grammar"] = log["fb_disabled"], log["fb_grammar"]
        print(f"MTPL fallback head_present={s['fb_head']} disabled={s['fb_disabled']} grammar={s['fb_grammar']}")
        lp = mtp.get("lp") or {"feats": {}, "logprobs_present": 0}
        s["lp_drafted"] = lp["feats"].get("m5_mtp_drafted")
        s["lp_logprobs"] = "present" if lp.get("logprobs_present") else "absent"
        s["lp_warn"] = log["lp_warn"]
        print(f"MTPL logprobs case=lp drafted={'none' if s['lp_drafted'] is None else s['lp_drafted']} "
              f"equal={'true' if mtp_pairs.get('lp') else 'false'} logprobs={s['lp_logprobs']} warn={s['lp_warn']}")
    if mode == "concurrent":
        s["sites"] = log["sites"]
        s["batched_failed"] = log["batched_failed"]
        print(f"MTPL echo sites={','.join(log['sites']) or 'none'} batched_failed={log['batched_failed']}")
        c1, c2 = mtp["c1"], mtp["c2"]
        s["overlap"] = bool(c1["t_first"] and c2["t_first"] and c1["t_first"] < c2["t_last"] and c2["t_first"] < c1["t_last"])
        s["concurrent_equal"] = sum(1 for k in ("c1", "c2") if mtp_pairs.get(k))
        print(f"MTPL concurrent equal={s['concurrent_equal']}/2 overlap={'true' if s['overlap'] else 'false'}")
    if mode == "stop":
        s["stop_bad"] = []
        for cid in STOP_IDS:
            a, b = mtp[cid], ar[cid]
            if cid == "think_budget":
                # budget run: finish equal on both arms and reasoning present (thinking really on)
                ok = a["finish"] == b["finish"] and a["finish"] in FINISH_ENUM and bool(a["reasoning"]) and bool(b["reasoning"])
            else:
                want = "length" if cid == "stop_len" else "stop"
                ok = b["finish"] == want and a["finish"] == want
            if cid == "stop_str":
                ok = ok and STOP_B[1][0] not in a["content"] and STOP_B[1][0] not in b["content"]
            print(f"MTPL stop case={cid} ok={'true' if ok else 'false'} finish={a['finish']}/{b['finish']}")
            if not ok:
                s["stop_bad"].append(cid)
    if mode == "stream":
        n = 4
        s["stream_n"] = n
        s["stream_eq"] = sum(1 for i in range(1, n + 1) if mtp[f"st{i}"]["content"] == mtp[f"ns{i}"]["content"])
        s["stream_fin"] = sum(1 for i in range(1, n + 1)
                              if mtp[f"st{i}"]["finish"] in FINISH_ENUM and mtp[f"ns{i}"]["finish"] in FINISH_ENUM)
        print(f"MTPL stream equal={s['stream_eq']}/{n} finish_ok={s['stream_fin']}/{n}")
    if mode == "toolcall":
        ids = [f"tool{i + 1}" for i in range(len(TOOL_PROMPTS))]
        n = len(ids)
        s["tool_n"] = n
        s["tool_eq"] = sum(1 for c in ids if mtp_pairs.get(c))
        s["tool_tail"] = sum(1 for c in ids if tail_after_tool_call(mtp[c]["content"]) == ""
                             and tail_after_tool_call(ar[c]["content"]) == "")
        s["tool_finish"] = sum(1 for c in ids if mtp[c]["finish"] == "tool_calls" and ar[c]["finish"] == "tool_calls")
        print(f"MTPL toolcall equal={s['tool_eq']}/{n} tail_empty={s['tool_tail']}/{n}")
    return s


def run(args) -> int:
    ctx = {}
    res, logs = {}, {}
    order = ("ar", "mtp") if args.mode == "long" else ("mtp", "ar")
    free_mb = None
    if args.mode == "long":
        free_mb = gpu_free_mb()
        print(f"MTPL gpu_free_mb={'none' if free_mb is None else free_mb}", flush=True)
    try:
        for arm in order:
            res[arm], logs[arm] = exec_arm(arm, args, ctx)
    except NotReady as e:
        print(f"MTPL NOT_RUN mode={args.mode} reason={e}", flush=True)
        return 3
    s = summarize(args, res, logs)
    ok, reason = verdict(args.mode, s)
    print(f"MTPL PASS mode={args.mode}" if ok else f"MTPL FAIL mode={args.mode} reason={reason}", flush=True)
    return 0 if ok else 1


def selftest() -> int:
    assert first_diff("abc", "abc") is None and first_diff("abcd", "abXd")[0] == 2
    base = {"skips": 0, "equal_fail": [], "markers": 0, "loops": 0, "expected": "batched", "route": "batched",
            "counts": (5, 0), "k1m_fallback": 0, "embed_host": 0, "head_loaded": 1, "pos0": 0.4}
    assert verdict("canary", base)[0]
    assert not verdict("canary", {**base, "equal_fail": ["canary"]})[0]
    assert not verdict("canary", {**base, "pos0": 0.05})[0]
    assert not verdict("canary", {**base, "route": "seq"})[0]
    assert not verdict("canary", {**base, "counts": (5, 1)})[0]
    assert verdict("canary", {**base, "expected": "seq", "route": "seq", "counts": (0, 4)})[0]
    p = parse_log("[LAIATH] rotated verify route=batched reason=default\n"
                  "[LAIATH] rotated verify counts batched=1 seq=0\n[LAIATH] rotated verify counts batched=4 seq=0\n")
    assert p["route"] == "batched" and p["counts"] == (4, 0)
    assert tuple(sp["id"] for sp in specs_for("stop")) == STOP_IDS
    assert thinking_field(16) == 16 and thinking_field(True) is True and thinking_field(False) is False
    print("MTPL SELFTEST PASS")
    return 0


def main() -> int:
    # A console codec (e.g. gbk) that cannot encode a server log char must not kill the _pump thread: a dead pump
    # stops writing server.log (truncating the evidence parse_log reads) and stops draining the server's stdout pipe.
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--gguf")
    ap.add_argument("--out")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--pool-blocks", type=int, default=0)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--exe", default=str(DEFAULT_EXE))
    ap.add_argument("--rot-verify", choices=("batched", "seq"), default="batched")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.mode and args.gguf and args.out):
        ap.error("--mode, --gguf and --out are required (or --selftest)")
    if not args.max_ctx:
        args.max_ctx = 16384 if args.mode == "long" else 8192
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
