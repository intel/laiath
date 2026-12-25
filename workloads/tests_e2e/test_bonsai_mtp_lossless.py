#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bonsai 27B MTP lossless driver (task 12-10-bonsai27b-mtp-enable, WP-VS1q1; contract C-MTPL).

Boots laiath-api twice, one after the other: the MTP arm (default argv) and the AR arm (same argv + `--no-mtp`),
sends the same greedy requests to both and compares text / finish_reason / tool_calls. Prints `MTPL ...` lines; the
last line is `MTPL PASS mode=<m>` or `MTPL FAIL mode=<m> reason=<r>`; exit 0 only on PASS, 3 on NOT_RUN.

    python test_bonsai_mtp_lossless.py --mode canary|solo|long|fallback|concurrent|stop|stream|toolcall \
        --gguf G --out DIR [--max-ctx N] [--pool-blocks N] [--port P] [--exe laiath-api] [--rot-verify batched|seq]
    python test_bonsai_mtp_lossless.py --mode cb-canary|cb-ar|cb-spec|cb-budget|cb-toolcall|cb-stop|cb-stream|cb-unrot \
        --gguf G --out DIR   (batched-decode modes of task 12-12-bonsai27b-batch-decode, WP-VS1q1)
    python test_bonsai_mtp_lossless.py --selftest

Order of the arms: MTP first, then AR; the `long` mode runs AR first, because its 4-turn chat replays the AR arm's
assistant turns identically to both arms. Every loop here is bounded by a list length or a counter; the only wall-clock
bound is the 900 s readiness timeout (validation-testset s5a).
"""
from __future__ import annotations

import argparse
import contextlib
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

CB_MODES = ("cb-canary", "cb-ar", "cb-spec", "cb-budget", "cb-toolcall", "cb-stop", "cb-stream", "cb-unrot")
MODES = ("canary", "solo", "long", "fallback", "concurrent", "stop", "stream", "toolcall") + CB_MODES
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
        out = [spec(f"stop_a{i + 1}", _u(p), 40) for i, p in enumerate(STOP_A)]
        out.append(spec("stop_b", _u(STOP_B[0]), 96, stop=STOP_B[1]))
        out.append(spec("stop_c", _u(STOP_C), 7))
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


def post(sess, base, model, sp, stream=None):
    """One chat request. -> result dict (skip is None, 'http-<code>', 'timeout' or 'empty')."""
    import requests
    stream = sp["stream"] if stream is None else stream
    body = {"model": model, "messages": sp["messages"], "max_tokens": sp["max_tokens"], "temperature": 0.0,
            "top_k": 1, "stream": stream, "extras": dict(sp["extras"]),
            # an int is a thinking token budget (cb-budget); anything else is the on/off flag
            "thinking": sp["thinking"] if type(sp["thinking"]) is int else bool(sp["thinking"])}
    if sp.get("seed") is not None:
        body["seed"] = sp["seed"]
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
           "tok_s": 0.0, "ntok": 0, "t_first": None, "t_last": None, "lp_content": None, "n_finish": 0}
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
            res["lp_content"] = (ch.get("logprobs") or {}).get("content")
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
                        if sp.get("on_chunk"):
                            sp["on_chunk"](nchunk)
                    res["reasoning"] += dl.get("reasoning_content") or dl.get("reasoning") or ""
                    for tc in dl.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), ["", ""])
                        fn = tc.get("function") or {}
                        c[0] += fn.get("name") or ""
                        c[1] += fn.get("arguments") or ""
                    if ch.get("finish_reason"):
                        res["finish"] = ch["finish_reason"]
                        res["n_finish"] += 1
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
        for cid in ("stop_a1", "stop_a2", "stop_b", "stop_c"):
            a, b = mtp[cid], ar[cid]
            want = "length" if cid == "stop_c" else "stop"
            ok = b["finish"] == want and a["finish"] == want
            if cid == "stop_b":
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


# --------------------------------------------------------------------------
# cb-* modes (task 12-12-bonsai27b-batch-decode, WP-VS1q1; contract C-ECHO of plan.md section 6)
# One server per boot with --max-concurrent 4. Every mode first runs each prompt alone (solo reference), then the same
# prompts concurrently at N sessions, and compares text and finish_reason per session. Every loop below is bounded by a
# list length, a counter or a named constant; no wall-clock kill (validation-testset s5a).
# --------------------------------------------------------------------------
CB_SEED = 1234
CB_ROUTE_RE = re.compile(r"\[LAIATH\] rotated batched route site=([a-z0-9_.]+) n=(\d+) m=(\d+)")
CB_COUNTS_RE = re.compile(r"\[LAIATH\] rotated batched counts ar=(\d+) draft=(\d+) verify=(\d+) chain=(\d+) ragged=(\d+) "
                          r"k0_rows=(\d+) truncated=(\d+) seq_fallback=(\d+) draft_loop=(\d+)")
CB_COUNT_KEYS = ("seq_fallback", "ar", "draft", "verify", "chain", "ragged", "k0_rows", "truncated", "draft_loop")
NEAR_TIE_LOGIT_MARGIN = 2.0  # PROXY, cb_batch_n_m_verify_paged_equiv_test.rs:63
UNROT_EOS_MASK_MIN = 4  # eos_mask.rs Qwen35Dense row (:29-33); Qwen3.8 matches no model-name row
STOP_TEXTS = ("<|im_end|>", "<|endoftext|>")  # special tokens decode to their literal text, tokenizer.rs:1176-1185
MAX_REANCHOR = 8
JOIN_AFTER_CHUNKS = 32
JOIN_WAIT_S = 600
CB_PROMPTS = [SOLO[0][1], SOLO[1][1], SOLO[2][1], SOLO[3][1]]  # prose, code, math, list
CB_THINK_BUDGETS = [9, 17, 25, 40]
# V12 b1 only; must keep B + k + 1 <= 26, the solo natural close of CB_PROMPTS[3] on Qwen3.8-27B-Q4_K_M (runs/V12-20261212T143524Z.log:1713)
UNROT_B1_THINK_BUDGET = 17
CB_MAXTOK_CAPS = [7, 18, 33, 50]
CB_STOP_STR = ("Write the digits 1 to 20 separated by single spaces, nothing else.", ["8"])
CB_STOP_STR2 = ("Write the digits 1 to 20 separated by commas, nothing else.", ["5"])
CB_MAX_TOKENS = 96
TAG_RE = re.compile(r"</?think>")
RENDER_VARIANTS = ("", "<think>\n", "<think>\n\n</think>\n\n")


def cspec(sid, messages, max_tokens, thinking=False, **kw):
    return spec(sid, messages, max_tokens, thinking, seed=CB_SEED, **kw)


def parse_cb_log(text: str) -> dict:
    """Facts of one server log: route sites (n >= 2), the LAST counts line, refused echoes, rotated lines, panics."""
    out = {"routes": set(), "counts": {k: 0 for k in CB_COUNT_KEYS}, "refused": 0, "rotated_lines": 0, "panics": 0}
    for raw in text.splitlines():
        ln = ANSI_RE.sub("", raw)
        if ECHO_PREFIX in ln:
            out["refused"] += 1
        if "[LAIATH] rotated batched" in ln:
            out["rotated_lines"] += 1
        if "panicked at" in ln:
            out["panics"] += 1
        m = CB_ROUTE_RE.search(ln)
        if m and int(m.group(2)) >= 2:
            out["routes"].add(m.group(1))
        m = CB_COUNTS_RE.search(ln)
        if m:  # the LAST counts line wins
            ar, dr, ve, ch, rg, kz, tr, sf, dl = (int(x) for x in m.groups())
            out["counts"] = dict(zip(CB_COUNT_KEYS, (sf, ar, dr, ve, ch, rg, kz, tr, dl)))
    return out


def fnum(f, k):
    v = f.get(k)
    return v if isinstance(v, (int, float)) else 0


class CB:
    def __init__(self, mode):
        self.mode, self.bad, self.logs = mode, [], []
        self.acc_ok, self.drafted, self.req = [], 0, 0
        self.unrot = {}


@contextlib.contextmanager
def cb_server(args, cb, tag, no_mtp=False, draft_k=None, extra_env=None):
    """Boot one server (--max-concurrent 4); yields (session, base, model); always stops it and keeps its log."""
    import requests
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    argv = build_argv(args.exe, args.gguf, args.port, args.max_ctx, 4, args.pool_blocks, no_mtp)
    env = server_env(args.exe, {**os.environ, "NO_PROXY": "127.0.0.1,localhost"})
    env.pop("LAIATH_ROT_VERIFY_SEQ", None)
    env.pop("LAIATH_MTP_DRAFT_SIZE", None)
    if draft_k:
        env["LAIATH_MTP_DRAFT_SIZE"] = str(draft_k)
    env.pop("LAIATH_EOS_MASK_MIN_TOKENS", None)  # phases A and B run at the engine default
    env.update(extra_env or {})
    srv = Server(tag, argv, env, out / "server.log")
    base = f"http://127.0.0.1:{args.port}"
    t0 = time.time()
    srv.start()
    try:
        if not wait_ready(base, srv.proc, timeout=READY_TIMEOUT_S):
            raise NotReady(f"{tag} server not ready")
        echo_phase(f"ready_{tag}", time.time() - t0)
        sess = requests.Session()
        sess.trust_env = False
        model = sess.get(f"{base}/v1/models", timeout=30).json()["data"][0]["id"]
        yield sess, base, model
    finally:
        srv.stop()
        cb.logs.append(srv.log_text())


def conc(sess, base, model, sps):
    """Run the specs concurrently (one thread each). -> results in spec order."""
    res = [None] * len(sps)

    def work(i):
        res[i] = post(sess, base, model, sps[i])

    thr = [threading.Thread(target=work, args=(i,)) for i in range(len(sps))]
    for t in thr:
        t.start()
    for t in thr:
        t.join()
    return res


def solo_all(sess, base, model, sps):
    return [post(sess, base, model, sp) for sp in sps]


def pair_ok(ref, got, tools=False, check=None):
    if ref["skip"] or got["skip"]:
        return False, None
    d = first_diff(full_text(ref), full_text(got))
    ok = d is None and ref["finish"] == got["finish"]
    if ok and tools:
        ok = ref["tools"] == got["tools"]
    if ok and leak_markers(got["content"]):
        ok = False
    if ok and check is not None:
        ok = bool(check(ref, got))
    return ok, d


def eq_group(cb, case, n, m, refs, gots, tools=False, check=None):
    """Print one `MTPL cb equal` line for a group of (solo ref, batched reply) pairs; record failures."""
    ok_all, first = True, "none"
    for i, (r, g) in enumerate(zip(refs, gots)):
        ok, d = pair_ok(r, g, tools, check)
        if not ok:
            ok_all = False
            if first == "none":
                first = d[0] if d else f"skip={r['skip'] or g['skip']}" if (r["skip"] or g["skip"]) else f"finish={r['finish']}/{g['finish']}"
                print(f"MTPL cb detail case={case} req={i} finish={r['finish']}/{g['finish']} "
                      f"ref={(d[2] if d else '')!r} got={(d[1] if d else '')!r}")
    if len(refs) != len(gots) or not refs:
        ok_all = False
    print(f"MTPL cb equal case={case} n={n} m={m} ok={'true' if ok_all else 'false'} first_diff={first}")
    if not ok_all:
        cb.bad.append(case)
    return ok_all


def accept_rows(cb, k, solos, gots, max_tokens):
    """RT-44 / RT-49: per-request drafted / accepted of the N>=2 reply vs the solo MTP run of the same prompt."""
    for s, g, mt in zip(solos, gots, max_tokens):
        sd, sa = fnum(s["feats"], "m5_mtp_drafted"), fnum(s["feats"], "m5_mtp_accepted")
        bd, ba = fnum(g["feats"], "m5_mtp_drafted"), fnum(g["feats"], "m5_mtp_accepted")
        tail = int(g["ntok"] + k + 1 > mt)
        dg, ag = sd - bd, sa - ba
        ok = (0 <= dg <= k * (k + 1) // 2 and 0 <= ag <= k) if tail else (dg == 0 and ag == 0)
        cb.acc_ok.append(ok)
        cb.drafted += bd
        print(f"MTPL cb accept req={cb.req} tail={tail} d_gap={dg} a_gap={ag}")
        cb.req += 1


# ---- modes ----------------------------------------------------------------
def cb_mode_canary(args, cb):
    prompts = CB_PROMPTS[:2]
    with cb_server(args, cb, "mtp") as (sess, base, model):
        sps = [cspec(f"c{i}", p, 64) for i, p in enumerate(prompts)]
        refs = solo_all(sess, base, model, sps)
        eq_group(cb, "canary_spec", 2, 3, refs, conc(sess, base, model, sps))
        ex = {"engine.disable_mtp": "1"}
        sps = [cspec(f"a{i}", p, 64, extras=ex) for i, p in enumerate(prompts)]
        refs = solo_all(sess, base, model, sps)
        eq_group(cb, "canary_ar", 2, 1, refs, conc(sess, base, model, sps))


def cb_mode_ar(args, cb):
    with cb_server(args, cb, "ar", no_mtp=True) as (sess, base, model):
        sps = [cspec(f"p{i}", p, CB_MAX_TOKENS) for i, p in enumerate(CB_PROMPTS)]
        refs = solo_all(sess, base, model, sps)
        for n in (1, 2, 4):
            eq_group(cb, "ar", n, 1, refs[:n], conc(sess, base, model, sps[:n]))
        # join / leave: S1 leaves early (short max_tokens), S3 joins after S2 streamed JOIN_AFTER_CHUNKS tokens
        jl = [cspec("j1", CB_PROMPTS[0], 24), cspec("j2", CB_PROMPTS[1], CB_MAX_TOKENS), cspec("j3", CB_PROMPTS[2], 64)]
        jrefs = solo_all(sess, base, model, jl)
        ev = threading.Event()
        s2 = {**jl[1], "stream": True, "on_chunk": lambda c: ev.set() if c >= JOIN_AFTER_CHUNKS else None}
        res = [None, None, None]

        def w12(i, sp):
            res[i] = post(sess, base, model, sp)
            if i == 1:
                ev.set()  # S2 ended before the join point: release S3 anyway

        def w3():
            ev.wait(timeout=JOIN_WAIT_S)
            res[2] = post(sess, base, model, jl[2])

        thr = [threading.Thread(target=w12, args=(0, jl[0])), threading.Thread(target=w12, args=(1, s2)),
               threading.Thread(target=w3)]
        for t in thr:
            t.start()
        for t in thr:
            t.join()
        eq_group(cb, "join_leave", 3, 1, jrefs, res)


def cb_mode_spec(args, cb):
    sps = [cspec(f"p{i}", p, CB_MAX_TOKENS) for i, p in enumerate(CB_PROMPTS)]
    # The MTP arms boot first: validation_status.py checks the FIRST SERVER_ARGV
    # line against the case's declared server.argv (the MTP argv, no --no-mtp);
    # the --no-mtp AR reference boots last and the comparisons run after it.
    arms = []
    for k in (1, 2):
        with cb_server(args, cb, f"mtp_k{k}", draft_k=k) as (sess, base, model):
            solos = solo_all(sess, base, model, sps)
            arms.append((k, solos, [conc(sess, base, model, sps[:n]) for n in (1, 2, 4)]))
    with cb_server(args, cb, "ar", no_mtp=True) as (sess, base, model):
        ar_refs = solo_all(sess, base, model, sps)
    for k, solos, gots_n in arms:
        eq_group(cb, "solo_mtp_vs_ar", 1, k + 1, ar_refs, solos)
        for n, gots in zip((1, 2, 4), gots_n):
            eq_group(cb, "spec", n, k + 1, ar_refs[:n], gots)
            if n >= 2:
                accept_rows(cb, k, solos[:n], gots, [CB_MAX_TOKENS] * n)


def cb_mode_budget(args, cb):
    with cb_server(args, cb, "mtp") as (sess, base, model):
        tb = [cspec(f"t{i}", CB_PROMPTS[i], 128, CB_THINK_BUDGETS[i]) for i in range(4)]
        refs = solo_all(sess, base, model, tb)
        eq_group(cb, "think_budget", 4, 3, refs, conc(sess, base, model, tb))
        mt = [cspec(f"m{i}", CB_PROMPTS[i], CB_MAXTOK_CAPS[i]) for i in range(4)]
        refs = solo_all(sess, base, model, mt)
        eq_group(cb, "max_tokens", 4, 3, refs, conc(sess, base, model, mt),
                 check=lambda r, g: g["finish"] == "length" and g["ntok"] == r["ntok"])


def cb_mode_toolcall(args, cb):
    with cb_server(args, cb, "mtp") as (sess, base, model):
        sps = [cspec(f"tool{i}", _u(p), 128, tools=TOOLS) for i, p in enumerate(TOOL_PROMPTS)]
        refs = solo_all(sess, base, model, sps)
        eq_group(cb, "toolcall", 2, 3, refs, conc(sess, base, model, sps), tools=True,
                 check=lambda r, g: g["finish"] == "tool_calls" and bool(g["tools"])
                 and tail_after_tool_call(g["content"]) == "")


def cb_mode_stop(args, cb):
    eos = [cspec(f"e{i}", _u(p), 40) for i, p in enumerate(STOP_A)]
    sst = [cspec("s0", _u(CB_STOP_STR[0]), 96, stop=CB_STOP_STR[1]),
           cspec("s1", _u(CB_STOP_STR2[0]), 96, stop=CB_STOP_STR2[1])]

    def ends_stop(r, g):
        return g["finish"] == "stop"

    with cb_server(args, cb, "mtp") as (sess, base, model):
        for leg, ex, m in (("", {}, 3), ("_ar", {"engine.disable_mtp": "1"}, 1)):
            e = [{**s, "extras": dict(ex)} for s in eos]
            refs = solo_all(sess, base, model, e)
            eq_group(cb, "eos" + leg, 2, m, refs, conc(sess, base, model, e), check=ends_stop)
            st = [{**s, "extras": dict(ex)} for s in sst]
            refs = solo_all(sess, base, model, st)
            eq_group(cb, "stop_str" + leg, 2, m, refs, conc(sess, base, model, st), check=ends_stop)


def cb_mode_stream(args, cb):
    with cb_server(args, cb, "mtp") as (sess, base, model):
        sps = [cspec(f"p{i}", p, CB_MAX_TOKENS) for i, p in enumerate(CB_PROMPTS)]
        refs = solo_all(sess, base, model, sps)
        gots = []
        for a in (0, 2):  # two stream pairs, two different chunk splits (different prompts, different lengths)
            gots += conc(sess, base, model, [{**sp, "stream": True} for sp in sps[a:a + 2]])
        eq_group(cb, "stream", 2, 3, refs, gots,
                 check=lambda r, g: g["n_finish"] == 1 and g["finish"] in FINISH_ENUM and r["finish"] in FINISH_ENUM)


# ---- cb-unrot (V12): near-tie compare with re-anchor ------------------------
def margin_of(top: dict):
    v = sorted(top.values(), reverse=True)
    return (v[0] - v[1]) if len(v) >= 2 else None


def chat_stream(res):
    """(tokens, tops) from a chat reply's logprobs.content, or ([], [])."""
    toks, tops = [], []
    for c in res.get("lp_content") or []:
        toks.append(c.get("token", ""))
        tops.append({t.get("token", ""): t.get("logprob", 0.0) for t in (c.get("top_logprobs") or [])})
    return toks, tops


def align(text, toks):
    """Spans (start, end) of each token in `text`; a token that does not match at the cursor (a stripped tag) is empty."""
    spans, p = [], 0
    for t in toks:
        if t and text.startswith(t, p):
            spans.append((p, p + len(t)))
            p += len(t)
        else:
            spans.append((p, p))
    return spans


def render_raw(messages, variant):
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + \
        "<|im_start|>assistant\n" + variant


def raw_comp(sess, base, model, prompt, max_tokens, logprobs=2):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "top_k": 1, "seed": CB_SEED,
            "raw_prompt": True, "logprobs": logprobs, "stream": False}
    out = {"text": "", "toks": [], "tops": [], "finish": None, "skip": None, "ntok": None}
    try:
        r = sess.post(f"{base}/v1/completions", json=body, timeout=1800)
        if r.status_code != 200:
            out["skip"] = f"http-{r.status_code}"
            return out
        j = r.json()
        out["ntok"] = (j.get("usage") or {}).get("completion_tokens")
        ch = j["choices"][0]
        lp = ch.get("logprobs") or {}
        out.update(text=ch.get("text") or "", toks=list(lp.get("tokens") or []),
                   tops=[dict(t) for t in (lp.get("top_logprobs") or [])], finish=ch.get("finish_reason"))
    except Exception as e:
        out["skip"] = f"http-{type(e).__name__}"
    return out


def eos_route(fresh, idx, gpos, mask_n):
    """Which judge an EOS diff takes (pure). gpos < mask_n: the batched step itself was masked (a defect);
    fresh reference stream and idx < mask_n: the reference step was masked (oracle); else the reference is unmasked."""
    if gpos < mask_n:
        return "batched-mask"
    return "oracle" if fresh and idx < mask_n else "inline"


def eos_oracle_judge(probe, ctx, stop_keys, ref_tok, margin):
    """Judge the unmasked oracle probe of an EOS diff plus the masked context probe (pure, plan.md 16.14 delta 14).
    -> (ok, reason, rank, gap, best, chose_stop). The engine never emits an EOS-like token nor its logprob entry, so a
    greedy stop shows as finish=stop, completion_tokens 0, empty text (only with HTTP 200: `skip` unset)."""
    if probe.get("skip"):
        return False, "eos-oracle-skip", None, None, None, False
    chose_stop = False
    if not probe.get("tops"):
        if probe.get("finish") == "stop" and probe.get("ntok") == 0 and probe.get("text") == "":
            chose_stop, rank, gap = True, 1, None
        else:
            return False, "eos-oracle-skip", None, None, None, False
    else:
        top = probe["tops"][0]
        stops = [k for k in top if k in stop_keys]
        if not stops:
            return False, "eos-unranked", None, None, None, False
        stop = max(stops, key=top.get)
        rank = 1 + sum(1 for v in top.values() if v > top[stop])
        gap = max(top.values()) - top[stop]
        if not (rank == 1 or (rank == 2 and gap < margin)):
            return False, "eos-gap", rank, gap, None, False
    if ctx is None or ctx.get("skip"):
        return False, "eos-ctx-skip", rank, gap, None, chose_stop
    if not ctx.get("tops"):
        return False, "eos-oracle-context", rank, gap, None, chose_stop
    best = max(ctx["tops"][0], key=ctx["tops"][0].get)
    if best != ref_tok:
        return False, "eos-oracle-context", rank, gap, best, chose_stop
    return True, "ok", rank, gap, best, chose_stop


def near_tie(sess, base, model, messages, ref, got, max_tokens, base_prefix=None, gen_base=0, pend=None):
    """Compare `got` (a batched reply) with the solo AR `ref` (chat reply with logprobs).
    -> (ok, first_diff_pos|None, margin|None, diverged, reanchors, eos_flips). Heuristic alignment, PROXY margin 2.0.
    An EOS diff is judged by C-EOSJ (plan.md 16.14): inline, or deferred into `pend` for the phase C oracle."""
    stat = {"eos": 0}
    r = _near_tie(sess, base, model, messages, ref, got, max_tokens, base_prefix, gen_base, pend, stat)
    return (*r, stat["eos"])


def _near_tie(sess, base, model, messages, ref, got, max_tokens, base_prefix, gen_base, pend, stat):
    toks, tops = chat_stream(ref)
    rtext = ref["reasoning"] + ref["content"]
    gtext = got["reasoning"] + got["content"]
    if ref["skip"] or got["skip"] or not toks:
        return False, None, None, 0, 0
    spans = align(rtext, toks)
    prefix, consumed, reanchors, first_pos, first_margin, variant = "", 0, 0, None, None, None

    def why(reason, off, idx=None, mg=None, cand="", extra=""):  # every reject names its cause, like `unaligned` below
        print(f"MTPL cb detail near_tie reason={reason} pos={consumed + (idx or 0)} reanchors={reanchors} "
              f"margin={'na' if mg is None else f'{mg:.3f}'} tok={toks[idx] if idx is not None else ''!r} cand={cand!r} "
              f"ref={ref['finish']}/{ref.get('ntok')} got={got['finish']}/{got.get('ntok')} rlen={len(rtext)} glen={len(gtext)} "
              f"ref_at={rtext[max(0, off - 20):off + 20]!r} got_at={gtext[max(0, off - 20):off + 20]!r}{extra}")
    for _ in range(MAX_REANCHOR + 1):
        d = first_diff(rtext, gtext)
        if d is None:
            if not (ref["finish"] == got["finish"] or reanchors > 0):
                why("finish", 0)
            return ref["finish"] == got["finish"] or reanchors > 0, first_pos, first_margin, int(first_pos is not None), reanchors
        off = d[0]
        idx = next((i for i, (a, b) in enumerate(spans) if b > a and a <= off < b), None)
        if idx is None:
            # first_diff=-1: the diff offset lies in no solo token span (a length or
            # think-close boundary difference); print what differs there.
            print(f"MTPL cb detail unaligned off={off} rlen={len(rtext)} glen={len(gtext)} "
                  f"ref={ref['finish']}/{ref.get('ntok')}/r{len(ref['reasoning'])} "
                  f"got={got['finish']}/{got.get('ntok')}/r{len(got['reasoning'])} "
                  f"ref_at={rtext[max(0, off - 20):off + 20]!r} got_at={gtext[max(0, off - 20):off + 20]!r}")
            return False, first_pos if first_pos is not None else -1, first_margin, 1, reanchors
        mg = margin_of(tops[idx])
        if first_pos is None:
            first_pos, first_margin = consumed + idx, mg
        if off >= len(gtext) and got["finish"] == "stop":  # EOS candidate (C-EOSJ, plan.md 16.14)
            gpos = gen_base + consumed + idx
            ex = f" gpos={gpos} ntok={got.get('ntok')}"
            if spans[idx][0] != off:
                why("eos-midtoken", off, idx, mg, extra=ex)
                return False, first_pos, first_margin, 1, reanchors
            if got.get("ntok") != gpos:
                why("eos-pos", off, idx, mg, extra=ex)
                return False, first_pos, first_margin, 1, reanchors
            fresh = reanchors > 0 or base_prefix is not None
            route = eos_route(fresh, idx, gpos, UNROT_EOS_MASK_MIN)
            if route == "batched-mask":
                why("eos-batched-mask", off, idx, mg, extra=ex)
                return False, first_pos, first_margin, 1, reanchors
            if route == "inline":
                ecs = sorted((k for k in tops[idx] if k != toks[idx]), key=lambda k: tops[idx][k], reverse=True)
                if ecs and ecs[0] in STOP_TEXTS and mg is not None and mg < NEAR_TIE_LOGIT_MARGIN:
                    stat["eos"] += 1
                    return True, first_pos, first_margin, 1, reanchors
                why("eos-inline", off, idx, mg, ecs[0] if ecs else "", extra=ex)
                return False, first_pos, first_margin, 1, reanchors
            if pend is None:
                why("eos-oracle-unavailable", off, idx, mg, extra=ex)
                return False, first_pos, first_margin, 1, reanchors
            oprompt = (prefix if reanchors > 0 else base_prefix) + "".join(toks[:idx])
            ctx = raw_comp(sess, base, model, oprompt, 1, logprobs=20)  # masked context probe on this (phase B) server
            pend.append({"prompt": oprompt, "gpos": gpos, "idx": idx,
                         "ref_tok": toks[idx], "gap_ref": mg, "ctx": ctx})
            return True, first_pos, first_margin, 1, reanchors
        if mg is None or mg >= NEAR_TIE_LOGIT_MARGIN:
            why("margin", off, idx, mg)
            return False, first_pos, first_margin, 1, reanchors
        cands = sorted((k for k in tops[idx] if k != toks[idx]), key=lambda k: tops[idx][k], reverse=True)
        cand = cands[0] if cands else ""
        start = spans[idx][0]
        if not cand or not gtext.startswith(cand, start):  # flip_top2=0
            why("flip_top2", off, idx, mg, cand)
            if variant is not None:  # diagnostic only: the solo top-20 at the diff, gaps to top-1 (verdict unchanged)
                t20 = raw_comp(sess, base, model, prefix + "".join(toks[:idx]), 1, logprobs=20)
                top = t20["tops"][0] if t20["tops"] else {}
                print("MTPL cb detail near_tie top20 got_end=%d %s" % (int(start >= len(gtext)), " ".join(
                    f"{k!r}:{top[k] - max(top.values()):.3f}" for k in sorted(top, key=top.get, reverse=True))))
            return False, first_pos, first_margin, 1, reanchors
        if variant is None and base_prefix is not None:  # caller names the raw prompt the solo stream continues
            variant, prefix = "base", base_prefix
        if variant is None:  # find the raw rendering that reproduces the solo stream (render_ok)
            want = "".join(toks[:8])
            for v in RENDER_VARIANTS:
                t = raw_comp(sess, base, model, render_raw(messages, v), 8)
                if not t["skip"] and t["text"] == want:
                    variant = v
                    break
            if variant is None:
                print("MTPL cb detail unrot render-mismatch")
                return False, first_pos, first_margin, 1, reanchors
            prefix = render_raw(messages, variant)
        prefix += "".join(toks[:idx]) + cand
        consumed += idx + 1
        cont = raw_comp(sess, base, model, prefix, max(1, max_tokens - consumed))
        if cont["skip"] or not cont["toks"]:
            why(f"cont-{cont['skip'] or 'empty'}", off, idx, mg, cand)
            return False, first_pos, first_margin, 1, reanchors
        reanchors += 1
        toks, tops = cont["toks"], cont["tops"]
        rtext = TAG_RE.sub("", cont["text"])
        gtext = gtext[start + len(cand):]
        spans = align(rtext, toks)
    why("reanchor-cap", 0)
    return False, first_pos, first_margin, 1, reanchors


def near_group(cb, sess, base, model, case, n, specs, refs, gots, judge=True):
    """Judge one group; prints nothing. The verdict line waits for phase C (`finish_group`)."""
    ok_all, first, margin, div, anc, eflips, pend = True, "none", "na", 0, 0, 0, []
    for si, (sp, r, g) in enumerate(zip(specs, refs, gots)):
        n0 = len(pend)
        ok, pos, mg, dv, ra, ef = near_tie(sess, base, model, sp["messages"], r, g, sp["max_tokens"], pend=pend)
        for e in pend[n0:]:
            e.update(case=case, i=si)
        if g["finish"] != r["finish"] and not dv:
            ok = False
        ok_all &= bool(ok)
        div += dv
        anc += ra
        eflips += ef
        if pos is not None and first == "none":
            first, margin = pos, ("na" if mg is None else f"{mg:.3f}")
    return {"case": case, "n": n, "judge": judge, "ok": ok_all, "first": first, "margin": margin, "div": div,
            "nspec": len(specs), "anc": anc, "eos_flips": eflips, "pend": pend}


def finish_group(cb, rec, results):
    """Print the group verdict once the phase C oracle `results` (one per pend entry) are in. -> bool."""
    passed = sum(1 for r in results if r["ok"])
    ok = bool(rec["ok"]) and passed == len(results)
    print(f"MTPL cb {'equal' if rec['judge'] else 'info'} case={rec['case']} n={rec['n']} ok={'true' if ok else 'false'} "
          f"first_diff={rec['first']} margin={rec['margin']} diverged={rec['div']}/{rec['nspec']} reanchors={rec['anc']} "
          f"eos_flips={rec['eos_flips']} eos_oracle={passed}/{len(results)}")
    if rec["judge"] and not ok:
        cb.bad.append(rec["case"])
    return ok


def unrot_ar_line(cb, bd, ar_ok):
    cb.unrot["ar_ok"] = bd >= 1 and ar_ok
    print(f"MTPL cb unrot_ar batched_decode_steps={bd} ok={'true' if cb.unrot['ar_ok'] else 'false'}")


def eos_oracle_phase(args, cb, pends, server=cb_server, comp=raw_comp):
    """Phase C: one mask-off (LAIATH_EOS_MASK_MIN_TOKENS=0) --no-mtp server judges every deferred EOS diff.
    `pends` = list of pend lists -> list of result lists (one dict per entry). No boot when every pend is empty."""
    out = [[] for _ in pends]
    if not any(pends):
        return out
    with server(args, cb, "unrot_eos_oracle", no_mtp=True, extra_env={"LAIATH_EOS_MASK_MIN_TOKENS": "0"}) as (sess, base, model):
        for gi, pl in enumerate(pends):
            for e in pl:
                t = comp(sess, base, model, e["prompt"], 1, logprobs=20)
                ok, reason, rank, gap, best, cs = eos_oracle_judge(t, e.get("ctx"), STOP_TEXTS, e["ref_tok"],
                                                                   NEAR_TIE_LOGIT_MARGIN)
                res = {"ok": ok, "reason": reason, "rank": rank, "gap": gap, "best": best, "chose_stop": cs}
                out[gi].append(res)
                gr, gp = e["gap_ref"], res["gap"]
                print(f"MTPL cb detail eos_oracle case={e.get('case', '?')} i={e.get('i', '?')} pos={e['gpos']} j={e['idx']} "
                      f"rank={'na' if res['rank'] is None else res['rank']} "
                      f"gap={'na' if gp is None else f'{gp:.3f}'} "
                      f"gap_ref={'na' if gr is None else f'{gr:.3f}'} best={res['best']!r} reason={res['reason']} "
                      f"ok={int(res['ok'])} chose_stop={int(res['chose_stop'])} ntok={t.get('ntok', 'na')} "
                      f"finish={t.get('finish') or 'na'} ctx_top={'na' if res['best'] is None else repr(res['best'])}")
    return out


# Qwen3.8-27B-Q4_K_M template qwen38_chat_template.jinja:58-71, :91-92 (system turn with the xhigh instruction when
# enable_thinking is true and no reasoning_effort is sent) and :176-181 (generation prompt ends with "<think>\n").
QWEN38_THINK_SYS = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
                    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.")


def think_prompt(messages):
    return render_raw([{"role": "system", "content": QWEN38_THINK_SYS}] + messages, "<think>\n")


def budget_ref(toks, B, solo_reasoning):
    """Reason the solo raw stream `toks` is no valid reference for a think budget B, else None (pure)."""
    if any("</think>" in t for t in toks[:B]):
        return "no-forced-close"
    if len(toks) < B or TAG_RE.sub("", "".join(toks[:B])).strip() != TAG_RE.sub("", solo_reasoning).strip():
        return "ref-mismatch"
    return None


def reason_walk(sess, base, model, prefix, toks, tops, gr, B, k):
    """Walk the batched reasoning `gr` against the solo stream `toks` (continuing raw prompt `prefix`) under the near-tie
    rule. -> {cands: [(t, j)], flips, reason, off, prefix, toks, rtext, g}; t = tokens past B the forced close landed."""
    full = "".join(toks)
    g = full[:len(full) - len(full.lstrip())] + gr.strip()
    consumed = flips = 0
    res = {"cands": [], "flips": 0, "reason": None, "off": None, "prefix": prefix, "toks": toks, "rtext": "", "g": g}
    for _ in range(MAX_REANCHOR + 1):
        cut = next((i for i, t in enumerate(toks) if "</think>" in t), len(toks))
        natural = flips > 0 and cut < len(toks)  # a re-anchored continuation closed by itself before the forced close
        toks, tops = toks[:cut], tops[:cut]
        rtext = "".join(toks)
        spans = align(rtext, toks)
        ge = len(g.rstrip())
        res.update(prefix=prefix, toks=toks, flips=flips, rtext=rtext, g=g)

        def end(j):
            return spans[j - 1][1] if j else 0
        if rtext.startswith(g.rstrip()):
            J = [j for j in range(len(toks) + 1) if end(j) >= ge and rtext[ge:end(j)].strip() == ""]
            if not J:
                res.update(reason="mid-token", off=ge)
                return res
            cands = [(consumed + j - B, j) for j in J if 0 <= consumed + j - B <= k]
            if cands:
                res["cands"] = cands
                return res
            early = all(consumed + j - B < 0 for j in J)
            res.update(reason=("ref-natural-close" if natural else "early-close") if early else "extra-uncovered", off=ge)
            return res
        if g.rstrip().startswith(rtext):  # batched reasoning runs past the reference
            res.update(reason="extra-uncovered", off=len(rtext))
            return res
        off = first_diff(rtext, g)[0]
        idx = next((i for i, (a, b) in enumerate(spans) if b > a and a <= off < b), None)
        mg = margin_of(tops[idx]) if idx is not None else None
        cand = ""
        if idx is not None and mg is not None and mg < NEAR_TIE_LOGIT_MARGIN:
            cs = sorted((c for c in tops[idx] if c != toks[idx]), key=lambda c: tops[idx][c], reverse=True)
            cand = cs[0] if cs else ""
        if not cand or not g.startswith(cand, spans[idx][0]):
            res.update(reason="prefix", off=consumed + (idx if idx is not None else 0))
            return res
        prefix += "".join(toks[:idx]) + cand
        consumed += idx + 1
        flips += 1
        res["flips"] = flips
        n = B + k + 1 - consumed
        if n <= 0:
            res.update(reason="extra-uncovered", off=consumed)
            return res
        cont = raw_comp(sess, base, model, prefix, n)
        if cont["skip"] or not cont["toks"]:
            res.update(reason="reanchor-skip", off=consumed)
            return res
        g = g[spans[idx][0] + len(cand):]
        toks, tops = cont["toks"], cont["tops"]
        res.update(prefix=prefix, toks=toks)
    res.update(reason="reanchor-cap", off=consumed)
    return res


def _len_only_equal(a, b, toks, k):
    """True when one stripped text is a prefix of the other, longer by at most k+1 tokens of `toks`."""
    a, b = a.strip(), b.strip()
    s, lng = (a, b) if len(a) <= len(b) else (b, a)
    return lng.startswith(s) and len(lng) - len(s) <= len("".join(toks[-(k + 1):]))


def budget_late(sess, base, model, sp, r, g, k):
    """Check the A5 late-close bound of one budget pair: `g` (unrotated batched MTP) vs the solo raw reference."""
    out = {"t": None, "flips": 0, "late_ok": 0, "post_eq": 0, "reason": None, "off": None, "j_amb": None,
           "ref_ntok": None, "ref_at": "", "got_at": "", "prov": []}
    if r["skip"] or g["skip"]:
        out["reason"] = "skip"
        return out
    B = sp["thinking"]
    p0 = think_prompt(sp["messages"])
    R = raw_comp(sess, base, model, p0, B + k + 1)
    if R["skip"]:
        out["reason"] = "skip"
        return out
    out["ref_ntok"] = next((i for i, t in enumerate(R["toks"]) if "</think>" in t), len(R["toks"]))
    why = budget_ref(R["toks"], B, r["reasoning"])
    if why:
        out["reason"] = why
        return out
    W = reason_walk(sess, base, model, p0, R["toks"], R["tops"], g["reasoning"], B, k)
    out["flips"] = W["flips"]
    if W["reason"]:
        off = W["off"] or 0
        out.update(reason=W["reason"], off=off, ref_at=W["rtext"][max(0, off - 20):off + 20],
                   got_at=W["g"][max(0, off - 20):off + 20])
        return out
    out["late_ok"] = 1
    out["j_amb"] = len(W["cands"]) - 1
    out["t"] = W["cands"][0][0]
    last_off = None
    for t, j in W["cands"]:
        P2 = W["prefix"] + "".join(W["toks"][:j]) + "</think>"
        used = B + t + 1
        mt = g["ntok"] - used if g["finish"] == "length" else sp["max_tokens"] + k - used
        c2 = raw_comp(sess, base, model, P2, max(1, mt))
        ref2 = {"reasoning": "", "content": TAG_RE.sub("", c2["text"]).lstrip(), "skip": c2["skip"], "finish": c2["finish"],
                "lp_content": [{"token": a, "top_logprobs": [{"token": x, "logprob": y} for x, y in b.items()]}
                               for a, b in zip(c2["toks"], c2["tops"])]}
        got2 = {**g, "reasoning": "", "content": g["content"].lstrip()}
        pend = []
        ok, pos, _mg, _dv, _ra, _ef = near_tie(sess, base, model, sp["messages"], ref2, got2, max(1, mt), base_prefix=P2,
                                               gen_base=used, pend=pend)
        if not ok and g["finish"] == "length" and not c2["skip"]:
            ok = _len_only_equal(ref2["content"], got2["content"], c2["toks"], k)
        if pos is not None:
            last_off = pos
        if ok and not pend:
            out.update(t=t, post_eq=1)
            return out
        if ok:  # provisional: the verdict waits for the phase C oracle
            out["prov"].append((t, pend))
    out.update(reason="post", off=last_off)
    return out


def resolve_budget(d, results):
    """After phase C: the earliest provisional candidate whose probes all pass sets post_eq (`results` per prov entry)."""
    for (t, _pend), res in zip(d["prov"], results):
        if all(r["ok"] for r in res):
            d.update(t=t, post_eq=1, reason=None, off=None)
            return


def print_budget_detail(i, d):
    if not d["reason"]:
        return
    print(f"MTPL cb detail unrot_budget i={i} reason={d['reason']} off={d['off']} flips={d['flips']} "
          f"j_amb={'na' if d['j_amb'] is None else d['j_amb']} ref_ntok={'na' if d['ref_ntok'] is None else d['ref_ntok']} "
          f"ref_at={d['ref_at']!r} got_at={d['got_at']!r}")


def cb_mode_unrot(args, cb):
    plain = [cspec(f"p{i}", CB_PROMPTS[i], CB_MAX_TOKENS) for i in range(2)]
    budget = [cspec("b0", CB_PROMPTS[0], 128, CB_THINK_BUDGETS[0]), cspec("b1", CB_PROMPTS[3], 128, UNROT_B1_THINK_BUDGET)]
    draft_k = None
    k = draft_k or 2  # engine default: qwen_mtp_draft_size, state.rs:40
    with cb_server(args, cb, "unrot_mtp", draft_k=draft_k) as (sess, base, model):  # phase A
        a_solo = solo_all(sess, base, model, plain)
        a_plain = conc(sess, base, model, plain)
        a_budget = conc(sess, base, model, budget)
    with cb_server(args, cb, "unrot_ar", no_mtp=True) as (sess, base, model):  # phase B
        lp = {"logprobs": True, "top_logprobs": 2}
        b_plain = solo_all(sess, base, model, [{**s, **lp} for s in plain])
        b_budget = solo_all(sess, base, model, [{**s, **lp} for s in budget])
        b_ar = conc(sess, base, model, plain)
        recs = [near_group(cb, sess, base, model, "unrot_plain", 2, plain, b_plain, a_plain),
                near_group(cb, sess, base, model, "unrot_solo_mtp", 1, plain, b_plain, a_solo),
                near_group(cb, sess, base, model, "unrot_budget", 2, budget, b_budget, a_budget, judge=False)]
        late = [budget_late(sess, base, model, sp, r, g, k) for sp, r, g in zip(budget, b_budget, a_budget)]
        recs.append(near_group(cb, sess, base, model, "unrot_ar", 2, plain, b_plain, b_ar))
        h = sess.get(f"{base}/health", timeout=30)
        cb.unrot["health"] = h.status_code == 200
    for bi, bl in enumerate(late):
        for _t, pl in bl["prov"]:
            for e in pl:
                e.update(case="unrot_budget", i=bi)
    # phase C: one mask-off oracle boot judges every deferred EOS diff (none deferred -> no boot)
    plists = [r["pend"] for r in recs] + [pl for bl in late for _t, pl in bl["prov"]]
    res_all = eos_oracle_phase(args, cb, plists)
    for r, res in zip(recs, res_all):
        r["res"] = res
    ri = len(recs)
    for bl in late:
        resolve_budget(bl, res_all[ri:ri + len(bl["prov"])])
        ri += len(bl["prov"])
    oks = [finish_group(cb, r, r["res"]) for r in recs]
    ar_ok = oks[3]
    d = sum(fnum(r["feats"], "m3_batched_draft_steps") for r in a_plain)
    print(f"MTPL cb unrot_batched draft_steps={d}")
    cb.unrot["draft_steps"] = d
    for i, d in enumerate(late):
        print_budget_detail(i, d)
    na = lambda v: "na" if v is None else v
    late_ok = int(all(d["late_ok"] for d in late))
    post_eq = int(all(d["post_eq"] for d in late))
    print("MTPL cb unrot_budget k=%d late_close=%s,%s flips=%s,%s late_ok=%d post_close_eq=%d ref_ntok=%s,%s" % (
        k, na(late[0]["t"]), na(late[1]["t"]), late[0]["flips"], late[1]["flips"], late_ok, post_eq,
        na(late[0]["ref_ntok"]), na(late[1]["ref_ntok"])))
    cb.unrot["late_ok"], cb.unrot["post_eq"] = late_ok, post_eq
    complete = sum(int(r["finish"] in ("stop", "length") and bool((r["reasoning"] or "").strip() or (r["content"] or "").strip()))
                   for r in a_budget)
    print(f"MTPL cb unrot_budget complete={complete}/2")
    cb.unrot["budget_complete"] = complete
    cb.unrot["budget_steps_ok"] = all(fnum(r["feats"], "m3_batched_draft_steps") >= 1 for r in a_budget)
    # b0's forced close index in completion-token units (state.rs:26058) against b1's length: a token-index comparison of
    # two requests `conc` submits together, not a wall-clock proof (RT-88); b1's own close is judged by its late_ok.
    overlap = int(late[0]["late_ok"] == 1 and budget[0]["thinking"] + late[0]["t"] < a_budget[1]["ntok"])
    print("MTPL cb unrot_budget drafted=%s,%s batched_draft_steps=%s,%s close_overlap=%d" % (
        *(fnum(r["feats"], "m5_mtp_drafted") for r in a_budget), *(fnum(r["feats"], "m3_batched_draft_steps") for r in a_budget),
        overlap))
    cb.unrot["overlap"] = overlap
    unrot_ar_line(cb, sum(fnum(r["feats"], "m3_batched_decode_steps") for r in b_ar), ar_ok)


CB_RUN = {"cb-canary": cb_mode_canary, "cb-ar": cb_mode_ar, "cb-spec": cb_mode_spec, "cb-budget": cb_mode_budget,
          "cb-toolcall": cb_mode_toolcall, "cb-stop": cb_mode_stop, "cb-stream": cb_mode_stream, "cb-unrot": cb_mode_unrot}
CB_SITES = {"cb-canary": ("ar", "draft", "chain"), "cb-ar": ("ar",), "cb-spec": ("draft", "chain"),
            "cb-budget": ("chain",), "cb-toolcall": ("chain",), "cb-stop": ("chain",), "cb-stream": ("chain",)}
CB_DRAFT_MODES = ("cb-canary", "cb-spec", "cb-budget")


def cb_verdict(mode, bad, logs_facts, acc_ok, drafted):
    """(ok, reason) of a rotated cb mode from the per-log facts (pure; selftested)."""
    if bad:
        return False, "not-equal:" + ",".join(bad)
    cnt = {k: sum(f["counts"][k] for f in logs_facts) for k in CB_COUNT_KEYS}
    other = cnt["seq_fallback"] - cnt["draft_loop"]
    if sum(f["refused"] for f in logs_facts):
        return False, "refused>0"
    if sum(f["panics"] for f in logs_facts):
        return False, "panicked"
    if other != 0:
        return False, f"other_fallback={other}"
    if mode == "cb-ar" and cnt["seq_fallback"] != 0:
        return False, f"seq_fallback={cnt['seq_fallback']}"
    routes = set().union(*(f["routes"] for f in logs_facts)) if logs_facts else set()
    for site in CB_SITES[mode]:
        if site not in routes:
            return False, f"route-{site}-unseen"
    if mode in CB_DRAFT_MODES and not (cnt["draft"] >= 1 and cnt["draft_loop"] == 0 and cnt["seq_fallback"] == 0):
        return False, f"draft-not-fused draft={cnt['draft']} draft_loop={cnt['draft_loop']} seq_fallback={cnt['seq_fallback']}"
    if mode == "cb-ar" and cnt["ar"] < 1:
        return False, "ar=0"
    if mode == "cb-budget":
        for k in ("truncated", "k0_rows", "ragged"):
            if cnt[k] < 1:
                return False, f"{k}=0"
    if mode == "cb-spec":
        if not acc_ok or not all(acc_ok) or drafted <= 0:
            return False, f"accept exact_ok=0 drafted={drafted}"
    return True, "ok"


def run_cb(args) -> int:
    cb = CB(args.mode)
    try:
        CB_RUN[args.mode](args, cb)
    except NotReady as e:
        print(f"MTPL NOT_RUN mode={args.mode} reason={e}", flush=True)
        return 3
    facts = [parse_cb_log(t) for t in cb.logs]
    if args.mode == "cb-unrot":
        rot = sum(f["rotated_lines"] for f in facts)
        alive = int(bool(cb.unrot.get("health")) and not sum(f["panics"] for f in facts))
        print(f"MTPL cb rotated_lines={rot}")
        print(f"MTPL cb alive={alive}")
        reason = "ok"
        if cb.bad:
            reason = "not-equal:" + ",".join(cb.bad)
        elif cb.unrot.get("draft_steps", 0) < 1:
            reason = "draft_steps=0"
        elif not cb.unrot.get("budget_steps_ok"):
            reason = "unrot_budget_draft_steps=0"
        elif cb.unrot.get("budget_complete") != 2:
            reason = "unrot_budget_incomplete"
        elif not cb.unrot.get("late_ok"):
            reason = "unrot_budget_late_close"
        elif not cb.unrot.get("post_eq"):
            reason = "unrot_budget_post_close"
        elif not cb.unrot.get("overlap"):
            reason = "close_overlap=0"
        elif not cb.unrot.get("ar_ok"):
            reason = "unrot_ar"
        elif rot != 0:
            reason = f"rotated_lines={rot}"
        elif not alive:
            reason = "not-alive"
        ok = reason == "ok"
    else:
        cnt = {k: sum(f["counts"][k] for f in facts) for k in CB_COUNT_KEYS}
        routes = set().union(*(f["routes"] for f in facts)) if facts else set()
        for site in ("ar", "draft", "verify", "chain"):
            print(f"MTPL cb route site={site} seen={int(site in routes)}")
        print("MTPL cb counts " + " ".join(f"{k}={cnt[k]}" for k in CB_COUNT_KEYS[:8]) +
              f" draft_loop={cnt['draft_loop']} other_fallback={cnt['seq_fallback'] - cnt['draft_loop']}")
        if args.mode in CB_DRAFT_MODES:
            print(f"MTPL cb draft_fused_ok={int(cnt['draft'] >= 1 and cnt['draft_loop'] == 0 and cnt['seq_fallback'] == 0)}")
        print(f"MTPL cb refused={sum(f['refused'] for f in facts)}")
        if args.mode == "cb-spec":
            print(f"MTPL cb accept exact_ok={int(bool(cb.acc_ok) and all(cb.acc_ok) and cb.drafted > 0)}")
        ok, reason = cb_verdict(args.mode, cb.bad, facts, cb.acc_ok, cb.drafted)
    print(f"MTPL PASS mode={args.mode}" if ok else f"MTPL FAIL mode={args.mode} reason={reason}", flush=True)
    return 0 if ok else 1


def cb_selftest():
    lg = ("[LAIATH] rotated batched route site=ar n=2 m=1\n[LAIATH] rotated batched route site=draft n=1 m=3\n"
          "[LAIATH] rotated batched counts ar=1 draft=1 verify=1 chain=1 ragged=0 k0_rows=0 truncated=0 "
          "seq_fallback=2 draft_loop=2\n[LAIATH] rotated batched counts ar=3 draft=2 verify=2 chain=1 ragged=1 "
          "k0_rows=1 truncated=1 seq_fallback=4 draft_loop=4\n")
    f = parse_cb_log(lg)
    assert f["routes"] == {"ar"} and f["counts"]["draft_loop"] == 4 and f["counts"]["ar"] == 3 and f["refused"] == 0
    rt = ("[LAIATH] rotated batched route site=verify n=2 m=3\n[LAIATH] rotated batched route site=chain n=2 m=3\n"
          "[LAIATH] rotated batched route site=draft n=2 m=3\n")
    f2_loop = parse_cb_log(lg + rt)
    lg_fused = lg.rsplit("[LAIATH] rotated batched counts", 1)[0] + (
        "[LAIATH] rotated batched counts ar=3 draft=2 verify=2 chain=1 ragged=1 k0_rows=1 truncated=1 "
        "seq_fallback=0 draft_loop=0\n")
    f2 = parse_cb_log(lg_fused + rt)
    assert f2["counts"]["draft_loop"] == 0 and f2["counts"]["seq_fallback"] == 0 and f2["routes"] == {"ar", "draft", "verify", "chain"}
    assert cb_verdict("cb-budget", [], [f2], [], 0)[0]
    # positive controls: each mutation must flip the verdict
    assert not cb_verdict("cb-budget", ["x"], [f2], [], 0)[0]
    assert not cb_verdict("cb-budget", [], [{**f2, "refused": 1}], [], 0)[0]
    assert not cb_verdict("cb-budget", [], [{**f2, "counts": {**f2["counts"], "seq_fallback": 9}}], [], 0)[0]
    assert not cb_verdict("cb-budget", [], [{**f2, "counts": {**f2["counts"], "ragged": 0}}], [], 0)[0]
    assert cb_verdict("cb-budget", [], [{**f2, "routes": {"ar", "draft", "verify"}}], [], 0) == (False, "route-chain-unseen")
    assert cb_verdict("cb-canary", [], [{**f2, "routes": {"ar", "draft", "chain"}}], [], 0)[0]
    assert cb_verdict("cb-ar", [], [f2], [], 0)[0]
    assert not cb_verdict("cb-ar", [], [f2_loop], [], 0)[0]  # seq_fallback != 0 in an AR-only mode
    assert not cb_verdict("cb-spec", [], [f2], [True], 0)[0] and cb_verdict("cb-spec", [], [f2], [True], 5)[0]
    # hidden-loop negatives: a D6a-shaped loop fixture fails every draft mode as draft-not-fused
    for md, ac, dr in (("cb-canary", [], 0), ("cb-spec", [True], 5), ("cb-budget", [], 0)):
        ok_, why = cb_verdict(md, [], [f2_loop], ac, dr)
        assert not ok_ and why.startswith("draft-not-fused"), (md, why)
    assert cb_verdict("cb-canary", [], [{**f2, "counts": {**f2["counts"], "draft": 0}}], [], 0)[1].startswith("draft-not-fused")
    assert cb_verdict("cb-budget", [], [{**f2, "counts": {**f2["counts"], "draft_loop": 2, "seq_fallback": 2}}], [], 0)[1].startswith(
        "draft-not-fused")
    assert margin_of({"a": -0.1, "b": -1.0}) > 0.8 and margin_of({"a": -0.1}) is None
    assert align("abcd", ["ab", "<think>", "cd"]) == [(0, 2), (2, 2), (2, 4)]
    # V12 unrot_budget: budget_ref / reason_walk / think_prompt legs (no server; raw_comp stubbed where a flip re-anchors)
    assert budget_ref(["<think>", "a", "b"], 3, "ab") is None
    assert budget_ref(["a", "</think>", "b"], 3, "a") == "no-forced-close"
    assert budget_ref(["a", "b", "c"], 3, "abX") == "ref-mismatch"
    assert budget_ref(["a", "b"], 3, "ab") == "ref-mismatch"
    t6 = list("abcdef")
    tp6 = [{"x": 0.0, "y": -5.0}] * 6

    def walk(toks, tops, gr):
        return reason_walk(None, "", "", "P", toks, tops, gr, 3, 2)
    assert [walk(t6, tp6, "abc")[k] for k in ("reason", "cands")] == [None, [(0, 3)]]
    assert walk(t6, tp6, "abcde")["cands"] == [(2, 5)]
    assert walk(t6, tp6, "abcdef")["reason"] == "extra-uncovered"
    assert walk(t6, tp6, "ab")["reason"] == "early-close"
    w = walk(t6, tp6, "abXde")
    assert w["reason"] == "prefix" and w["off"] == 2
    assert [t for t, _ in walk(["a", "b", "\n\n", "d", "e", "f"], tp6, "ab\n\n")["cands"]] == [0]
    assert [t for t, _ in walk(["a", "b", "c", "\n", "d", "e"], tp6, "abc\n")["cands"]] == [0, 1]
    flip_tops = list(tp6)
    flip_tops[1] = {"b": 0.0, "X": -0.5}
    orig_raw = raw_comp
    try:
        globals()["raw_comp"] = lambda *a: {"text": "cdef", "toks": list("cdef"), "tops": [{"x": 0.0, "y": -5.0}] * 4,
                                            "finish": "length", "skip": None}
        w = walk(t6, flip_tops, "aXcd")
        assert w["reason"] is None and [t for t, _ in w["cands"]] == [1] and w["flips"] == 1
        flip_tops[1] = {"b": 0.0, "X": -3.0}
        assert walk(t6, flip_tops, "aXcd")["reason"] == "prefix"
        flip_tops[1] = {"b": 0.0, "X": -0.5}
        globals()["raw_comp"] = lambda *a: {"text": "", "toks": [], "tops": [], "finish": None, "skip": "http-x"}
        assert walk(t6, flip_tops, "aXcd")["reason"] == "reanchor-skip"
        # RT-92: a re-anchored continuation holding </think> before B labels the early end ref-natural-close
        nat_tops = list(tp6)
        nat_tops[0] = {"a": 0.0, "X": -0.5}
        globals()["raw_comp"] = lambda *a: {"text": "c</think>", "toks": ["c", "</think>"], "tops": [{"x": 0.0, "y": -5.0}] * 2,
                                            "finish": "length", "skip": None}
        wn = walk(t6, nat_tops, "Xc")
        assert wn["reason"] == "ref-natural-close" and wn["flips"] == 1
        # RT-93: budget_late with t > 0 and a post-close continuation that equals the batched content
        calls = []
        sq = [{"text": "abcdef", "toks": list("abcdef"), "tops": [{"x": 0.0, "y": -5.0}] * 6, "finish": "length", "skip": None},
              {"text": "XY", "toks": list("XY"), "tops": [{"x": 0.0, "y": -5.0}] * 2, "finish": "length", "skip": None}]

        def seq_raw(sess_, base_, model_, prompt_, mt_):
            calls.append(prompt_)
            return sq[len(calls) - 1]
        globals()["raw_comp"] = seq_raw
        out = budget_late(None, "", "", {"thinking": 3, "messages": [{"role": "user", "content": "q"}], "max_tokens": 8},
                          {"skip": None, "reasoning": "abc"},
                          {"skip": None, "reasoning": "abcde", "content": "XY", "ntok": 8, "finish": "length"}, 2)
        assert out["t"] == 2 and out["post_eq"] == 1 and out["late_ok"] == 1, out
        assert len(calls) == 2 and calls[1].endswith("abcde</think>"), calls
    finally:
        globals()["raw_comp"] = orig_raw
    tpm = think_prompt([{"role": "user", "content": "q"}])
    assert tpm.startswith("<|im_start|>system\nReasoning effort is set to xhigh.")
    assert tpm.endswith("<|im_start|>assistant\n<think>\n")
    # budget_late reads only r["reasoning"]: the reference comes from budget_ref over a raw token list
    assert budget_ref(["a", "b", "c", "d"], 3, "abc") is None
    eos_selftest()


def eos_selftest():
    """C-EOSJ (plan.md 16.14): route, oracle judge, near_tie EOS paths, phase C plumbing, finish_group (all stubbed)."""
    import io
    assert eos_route(False, 2, 2, 4) == "batched-mask" and eos_route(True, 3, 89, 4) == "oracle"
    assert eos_route(True, 4, 90, 4) == "inline" and eos_route(False, 2, 10, 4) == "inline"
    M = NEAR_TIE_LOGIT_MARGIN
    st = STOP_TEXTS
    cx = {"tops": [{" In": -0.1, " At": -2.0}], "skip": None}

    def pr(tops=(), finish="length", ntok=1, text="x", skip=None):
        return {"tops": list(tops), "finish": finish, "ntok": ntok, "text": text, "skip": skip}
    pstop = pr(finish="stop", ntok=0, text="")
    j = eos_oracle_judge(pstop, cx, st, " In", M)
    assert j[0] and j[1] == "ok" and j[2] == 1 and j[3] is None and j[4] == " In" and j[5] is True, j
    assert eos_oracle_judge(pr(finish="length", ntok=1, text=""), cx, st, " In", M)[:2] == (False, "eos-oracle-skip")
    assert eos_oracle_judge(pr(finish="stop", ntok=0, text="x"), cx, st, " In", M)[:2] == (False, "eos-oracle-skip")
    assert eos_oracle_judge(pr(skip="http-500", finish="stop", ntok=0, text=""), cx, st, " In", M)[:2] == (False, "eos-oracle-skip")
    j = eos_oracle_judge(pr([{" In": -0.2, "<|endoftext|>": -0.7}]), cx, st, " In", M)
    assert j[:3] == (True, "ok", 2) and j[5] is False, j
    assert eos_oracle_judge(pr([{" In": -0.1, "<|im_end|>": -2.2}]), cx, st, " In", M)[:2] == (False, "eos-gap")
    assert eos_oracle_judge(pr([{" In": -0.1, " At": -0.2}]), cx, st, " In", M)[:2] == (False, "eos-unranked")
    assert eos_oracle_judge(pstop, {"tops": [{" At": -0.1, " In": -2.0}], "skip": None}, st, " In", M)[:2] == (False, "eos-oracle-context")
    assert eos_oracle_judge(pstop, {"tops": [], "skip": None}, st, " In", M)[:2] == (False, "eos-oracle-context")
    assert eos_oracle_judge(pstop, {"tops": [], "skip": "http-500"}, st, " In", M)[:2] == (False, "eos-ctx-skip")
    assert eos_oracle_judge(pstop, None, st, " In", M)[:2] == (False, "eos-ctx-skip")

    class _R:
        status_code = 200

        @staticmethod
        def json():
            return {"usage": {"completion_tokens": 0}, "choices": [{"text": "", "finish_reason": "stop"}]}

    class _S:
        @staticmethod
        def post(*a, **kw):
            return _R()
    rc = raw_comp(_S(), "b", "m", "P", 1, logprobs=20)
    assert rc["ntok"] == 0 and rc["tops"] == [] and rc["finish"] == "stop" and rc["skip"] is None, rc

    def chat(toks, tops, finish="length"):
        return {"reasoning": "", "content": "".join(toks), "skip": None, "finish": finish, "ntok": len(toks),
                "lp_content": [{"token": t, "top_logprobs": [{"token": x, "logprob": y} for x, y in tp.items()]}
                               for t, tp in zip(toks, tops)]}

    def got(text, ntok):
        return {"reasoning": "", "content": text, "skip": None, "finish": "stop", "ntok": ntok}
    fl = {"x": 0.0, "y": -5.0}
    orig_raw = raw_comp
    sink = io.StringIO()
    try:
        # re-anchored stream: flip at idx 0 (B over A), then the continuation holds the diff at idx 3 (masked -> oracle)
        globals()["raw_comp"] = lambda *a, **kw: {"text": "xyz In", "toks": ["x", "y", "z", " In"], "finish": "length",
                                                  "skip": None, "tops": [fl, fl, fl, {" In": -0.1, "<|im_end|>": -0.6}]}
        ref = chat(["A", "b"], [{"A": 0.0, "B": -0.5}, fl])
        pend = []
        with contextlib.redirect_stdout(sink):
            r = near_tie(None, "", "", [], ref, got("Bxyz", 4), 10, base_prefix="P", pend=pend)
        assert r[0] and r[4] == 1 and r[5] == 0 and len(pend) == 1, (r, pend)
        assert pend[0]["prompt"] == "PBxyz" and pend[0]["ref_tok"] == " In" and pend[0]["gpos"] == 4 and pend[0]["idx"] == 3
        assert "ctx" in pend[0] and pend[0]["ctx"]["tops"], pend[0]
        with contextlib.redirect_stdout(sink):
            assert not near_tie(None, "", "", [], ref, got("Bxyz", 4), 10, base_prefix="P", pend=None)[0]
        # unmasked idx: inline accept, eos_flips 1
        t6 = ["a", "b", "c", "d", "e", " In"]
        ref = chat(t6, [fl] * 5 + [{" In": -0.1, "<|im_end|>": -0.6}])
        r = near_tie(None, "", "", [], ref, got("abcde", 5), 10, pend=[])
        assert r[0] and r[5] == 1
        ref = chat(t6, [fl] * 5 + [{" In": -0.1, " At": -0.6}])  # best non-ref key is no stop text
        with contextlib.redirect_stdout(sink):
            assert not near_tie(None, "", "", [], ref, got("abcde", 5), 10, pend=[])[0]
        # RT-121: the batched reply ends mid-token; boundary EOS with a wrong token count
        tp4 = [fl, fl, fl, {" In": -0.1, "<|im_end|>": -0.6}]
        ref = chat(["the", " day", ".", " In"], tp4)
        pend = []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = near_tie(None, "", "", [], ref, got("the da", 2), 10, pend=pend)
        assert not r[0] and "reason=eos-midtoken" in buf.getvalue() and pend == []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = near_tie(None, "", "", [], ref, got("the day.", 4), 10, pend=[])
        assert not r[0] and "reason=eos-pos" in buf.getvalue() and "gpos=3 ntok=4" in buf.getvalue()
        # batched step itself masked (gpos < 4): defect
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = near_tie(None, "", "", [], ref, got("the day.", 3), 10, pend=[])
        assert not r[0] and "reason=eos-batched-mask" in buf.getvalue()
    finally:
        globals()["raw_comp"] = orig_raw
    # phase C plumbing with a stub server and a stub comp
    entered, calls = [], []

    @contextlib.contextmanager
    def stub_srv(args, cb, name, no_mtp=False, draft_k=None, extra_env=None):
        entered.append((name, no_mtp, extra_env))
        yield None, "b", "m"
    reply = {"tops": [], "skip": None, "finish": "stop", "ntok": 0, "text": ""}

    def stub_comp(sess, base, model, prompt, mt, logprobs=2):
        calls.append((prompt, mt, logprobs))
        return reply
    ent = {"prompt": "P", "gpos": 9, "idx": 3, "ref_tok": " In", "gap_ref": 0.5, "case": "c", "i": 0,
           "ctx": {"tops": [{" In": -0.1, " At": -2.0}], "skip": None}}
    cb = CB("cb-unrot")
    assert eos_oracle_phase(None, cb, [[], []], server=stub_srv, comp=stub_comp) == [[], []] and entered == []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = eos_oracle_phase(None, cb, [[ent], []], server=stub_srv, comp=stub_comp)
    assert entered == [("unrot_eos_oracle", True, {"LAIATH_EOS_MASK_MIN_TOKENS": "0"})] and calls == [("P", 1, 20)]
    assert res[0][0]["ok"] and res[1] == []
    assert "reason=ok ok=1 chose_stop=1 ntok=0 finish=stop" in buf.getvalue(), buf.getvalue()
    for rep in ({"tops": [], "skip": None, "finish": "length", "ntok": 1, "text": ""},
                {"tops": [{"x": 0.0}], "skip": "http-500"}):
        reply = rep
        with contextlib.redirect_stdout(sink):
            res = eos_oracle_phase(None, cb, [[ent]], server=stub_srv, comp=stub_comp)
        assert not res[0][0]["ok"] and res[0][0]["reason"] == "eos-oracle-skip"
    # finish_group / unrot_ar_line
    rec = {"case": "k", "n": 2, "judge": True, "ok": True, "first": "none", "margin": "na", "div": 0, "nspec": 2, "anc": 0,
           "eos_flips": 0, "pend": []}
    bad = [{"ok": False}]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert finish_group(cb, rec, bad) is False
    assert "ok=false" in buf.getvalue() and "eos_oracle=0/1" in buf.getvalue() and cb.bad == ["k"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert finish_group(cb, {**rec, "judge": False, "case": "i"}, bad) is False
    assert buf.getvalue().startswith("MTPL cb info case=i") and cb.bad == ["k"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert finish_group(cb, rec, []) is True
    assert "eos_oracle=0/0" in buf.getvalue()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        unrot_ar_line(cb, 3, False)
    assert "unrot_ar batched_decode_steps=3 ok=false" in buf.getvalue() and cb.unrot["ar_ok"] is False
    # resolve_budget: earliest provisional candidate with all probes ok wins
    dd = {"prov": [(1, [ent]), (2, [ent])], "t": 0, "post_eq": 0, "reason": "post", "off": 3}
    resolve_budget(dd, [[{"ok": False}], [{"ok": True}]])
    assert dd["post_eq"] == 1 and dd["t"] == 2 and dd["reason"] is None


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
    cb_selftest()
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
    if args.mode in CB_MODES:
        return run_cb(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
