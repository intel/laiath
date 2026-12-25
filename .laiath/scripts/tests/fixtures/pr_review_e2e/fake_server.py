#!/usr/bin/env python
"""Stand-in for laiath-api (regress_parity.py injection LAIATH_PERF_SERVER_BIN). Test fixture only.

Args: --port N (others ignored). Env: FAKE_TOKENS (space separated token strings of every reply),
FAKE_PROMPTS (path of workloads/perf-sweep/prompts.json: the served usage.prompt_tokens is the matching
prompt's target_tokens), STUB_MAX_S (hard lifetime, default 120 s, so it never outlives its parent).
GET /ready, GET /v1/models, POST /v1/chat/completions (logprobs.content carries per-token bytes and
laiath_metrics.features is a plain-AR trace: prefill ran, no MTP/batched step).
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
tokens = os.environ.get("FAKE_TOKENS", "aa bb cc dd ee ff").split()
with open(os.environ["FAKE_PROMPTS"], encoding="utf-8") as f:
    _prompts = json.load(f)
BY_CONTENT = {v["content"]: v["target_tokens"] for v in _prompts.values() if isinstance(v, dict)}
FEATURES = {"prefill_chunk_count": 3, "m5_mtp_drafted": None, "m3_batched_decode_steps": 0,
            "m3_batched_draft_steps": 0, "m2_radix_hit": 3, "m6_grammar_active": 3}


class H(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/ready":
            self._send(200, {"ready": True})
        elif self.path == "/v1/models":
            self._send(200, {"data": [{"id": "fake-model"}]})
        else:
            self._send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        content = (req.get("messages") or [{}])[-1].get("content", "")
        resp = {
            "choices": [{
                "message": {"content": " ".join(tokens)},
                "logprobs": {"content": [{"token": t, "bytes": list(t.encode("utf-8"))} for t in tokens]},
            }],
            "usage": {"prompt_tokens": BY_CONTENT.get(content, 10), "completion_tokens": len(tokens)},
            "laiath_metrics": {"features": FEATURES},
        }
        self._send(200, resp)

    def log_message(self, *a):
        pass


_t = threading.Timer(float(os.environ.get("STUB_MAX_S", "120")), lambda: os._exit(0))
_t.daemon = True
_t.start()
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
