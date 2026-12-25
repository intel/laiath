#!/usr/bin/env python
"""Stand-in for laiath-api (perf_vs_base.py C-INJECT LAIATH_PERF_SERVER_BIN). Test file only.

Binds `--port N` on 127.0.0.1; GET /ready -> 200 {"ready": true}; GET /v1/models -> one model.
STUB_RECORD=<file>: write the argv (JSON list) at start.
STUB_NEVER_READY=1: /ready answers 503 forever (the runner must give up and stop this child).
STUB_READY_AFTER_S=<n>: /ready answers 503 until n seconds after start, then 200.
STUB_EXIT=<n>: exit with code n right after start (fail-fast readiness).
Runs until it is terminated by its parent.
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
rec = os.environ.get("STUB_RECORD")
if rec:
    with open(rec, "w", encoding="utf-8") as f:
        json.dump(args, f)

if os.environ.get("STUB_EXIT"):
    sys.exit(int(os.environ["STUB_EXIT"]))

port = int(args[args.index("--port") + 1])
never_ready = os.environ.get("STUB_NEVER_READY") == "1"
ready_at = time.time() + float(os.environ.get("STUB_READY_AFTER_S", "0"))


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
            ready = not never_ready and time.time() >= ready_at
            self._send(200 if ready else 503, {"ready": ready})
        elif self.path == "/v1/models":
            self._send(200, {"data": [{"id": "stub-model"}]})
        else:
            self._send(404, {})

    def log_message(self, *a):
        pass


# Hard bound by construction: the stub never outlives STUB_MAX_S (default 300 s) even if its parent dies.
_t = threading.Timer(float(os.environ.get("STUB_MAX_S", "300")), lambda: os._exit(0))
_t.daemon = True
_t.start()
HTTPServer(("127.0.0.1", port), H).serve_forever()
