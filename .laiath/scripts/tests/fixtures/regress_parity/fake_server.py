"""Fake laiath-api for _test_regress_parity.py (injected via LAIATH_PERF_SERVER_BIN).

Behaviour is set by FAKE_* environment variables. Bound: it exits itself after 120 s (Timer), so a dead test driver
never leaves it running.
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
ptok = json.load(open(os.environ["FAKE_PTOK_MAP"]))
if os.environ.get("FAKE_LOG_MARKER") == "1":
    print("[laiath] DROPKV_ROUND kept_newest_min=3", flush=True)
for _line in json.loads(os.environ.get("FAKE_LOG_LINES", "[]")):
    print(_line, flush=True)
print("fake-server-started", flush=True)
state = {"n": 0}
lock = threading.Lock()


class H(BaseHTTPRequestHandler):
    def _send(self, code, body):
        d = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def do_GET(self):
        if self.path == "/ready":
            self._send(200, {"ready": True})
        elif self.path == "/v1/models":
            self._send(200, {"data": [{"id": "fake"}]})
        elif self.path == "/v1/stats" and os.environ.get("FAKE_NO_STATS") != "1":
            n = state["n"]
            self._send(200, {"radix_cache": {
                "prefix_match_hits": n * int(os.environ.get("FAKE_STATS_HITS", "0")),
                "prefix_match_partial": n * int(os.environ.get("FAKE_STATS_PARTIAL", "0"))}})
        elif self.path == "/v1/metrics" and os.environ.get("FAKE_METRICS") == "1":
            v = state["n"] * int(os.environ.get("FAKE_METRICS_STEP", "1"))
            d = ("# TYPE laiath_expert_cache_hits_total counter\n"
                 'laiath_expert_cache_hits_total{process="a"} %d\n'
                 'laiath_expert_cache_hits_total{process="b"} %d\n' % (v, v)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(d)))
            self.end_headers()
            self.wfile.write(d)
        else:
            self._send(404, {})

    def _record(self, req):
        """FAKE_REC = a file; one JSON line per POST {path, body} (the test reads what the driver sent)."""
        if os.environ.get("FAKE_REC"):
            with lock:
                with open(os.environ["FAKE_REC"], "a", encoding="utf-8") as f:
                    f.write(json.dumps({"path": self.path, "body": req}) + "\n")

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._record(req)
        if self.path.startswith("/v1/admin/cache/"):
            verb = self.path.rsplit("/", 1)[-1]
            if verb == os.environ.get("FAKE_FAIL_VERB"):
                self._send(503, {"error": "no_radix"})
            elif verb == "open_session":
                self._send(200, {"verb": "open_cache_session", "outcome": "opened", "handle": "7",
                                 "schema_version": 1})
            else:
                self._send(200, {"verb": verb, "outcome": "ok", "handle": req.get("handle"), "schema_version": 1})
            return
        content = req["messages"][0]["content"]
        # the stimulus kind of this request (FAKE_FAIL_STIM=<kind> answers 500 to it)
        plan = req.get("execution_plan")
        is_policy = (isinstance(plan, dict) and isinstance(plan.get("workload"), dict)
                     and not plan.get("plan_id") and not plan.get("placement_hints"))
        stim = ("grammar" if req.get("response_format") else "policy" if is_policy
                else "hint" if plan is not None
                else "image" if isinstance(content, list)
                else "session" if (req.get("extras") or {}).get("engine.cache_session") else "")
        if stim and stim == os.environ.get("FAKE_FAIL_STIM"):
            self._send(500, {"error": "fake stimulus failure"})
            return
        with lock:
            state["n"] += 1
            n = state["n"]
        words = ["w%d" % i for i in range(12)]
        if os.environ.get("FAKE_DIVERGE") == "1" and n % 2 == 0:
            words[5] = "other"
        if os.environ.get("FAKE_REPEAT") == "1":
            words[3:6] = words[0:3]  # one 3-gram twice
        if os.environ.get("FAKE_LEAK") == "1":
            words[3] = "<eos>"
        toks = [(w + " ").encode() for w in words]
        choice = {"message": {"role": "assistant", "content": "".join(w + " " for w in words)}}
        if os.environ.get("FAKE_LOGPROBS", "1") == "1" and req.get("logprobs"):
            choice["logprobs"] = {"content": [{"token": t.decode(), "logprob": -0.1, "bytes": list(t),
                                               "top_logprobs": []} for t in toks]}
        pt = 5 if isinstance(content, list) else ptok[str(len(content))]
        if os.environ.get("FAKE_PTOK_SHORT") == "1":
            pt = pt // 2
        feats = json.loads(os.environ.get("FAKE_FEATURES", "{}"))
        if stim == "grammar":
            feats.setdefault("m6_grammar_active", True)
        elif stim == "policy":  # LRU maps to (RECENT, evict_policy) (execution_plan.rs:158-171)
            if plan["workload"].get("evict_policy") == "LRU":
                feats.setdefault("gdn_snapshot_policy", "RECENT")
                feats.setdefault("gdn_snapshot_policy_src", "evict_policy")
        elif stim == "hint":  # a hint is applied only with a non-empty plan_id (execution_plan.rs:204)
            plan_id = plan.get("plan_id") if isinstance(plan, dict) else None
            applied = bool(plan_id) and os.environ.get("FAKE_DROP_PLAN_ID") != "1"
            feats.setdefault("hint_tier_applied", 1 if applied else 255)
        self._send(200, {"choices": [choice],
                         "usage": {"prompt_tokens": pt, "completion_tokens": int(os.environ.get("FAKE_CT", "12"))},
                         "laiath_metrics": {"features": feats}})

    def log_message(self, *a):
        pass


threading.Timer(120, lambda: os._exit(0)).start()
HTTPServer(("127.0.0.1", port), H).serve_forever()
