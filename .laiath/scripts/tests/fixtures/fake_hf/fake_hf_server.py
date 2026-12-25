"""Fake Hugging Face mirror for model_source tests (127.0.0.1, no real network).

Routes:
  GET /api/models/<org>/<repo>/tree/<rev>?recursive=true  -> JSON file list
  GET /<org>/<repo>/resolve/<rev>/<file>                   -> 307 to /api/resolve-cache/<org>/<repo>/<file>
  GET /api/resolve-cache/<org>/<repo>/<file>               -> bytes (honours Range: bytes=N-)
`set_status(path, code)` overrides the response status of an exact request path (no query).
Every request is appended to `.requests` as (path, headers dict).
"""
from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _gguf(tag: str, n: int = 256) -> bytes:
    return (b"GGUF" + tag.encode() + b"-") * 1 + bytes((i * 7) % 251 for i in range(n))


REPOS = {
    "org/st-model": {
        "config.json": json.dumps({"architectures": ["FakeForCausalLM"], "hidden_size": 8}).encode(),
        "decision_config.json": json.dumps({"decision": "fake"}).encode(),
        "tokenizer.json": b'{"pad":"' + b"x" * (2 * 1024 * 1024) + b'"}',
        "model.safetensors": b"\x00" * 512,
    },
    "org/gg-model": {
        "config.json": json.dumps({"architectures": ["FakeForCausalLM"]}).encode(),
        "gg-model-Q4_K_M.gguf": _gguf("q4km"),
        "mmproj-gg-model.gguf": _gguf("mmproj"),
    },
    "org/multi-quant": {
        "config.json": json.dumps({"architectures": ["FakeForCausalLM"]}).encode(),
        "mq-Q8_0.gguf": _gguf("q80", 400),
        "mq-Q4_K_M.gguf": _gguf("q4km", 200),
        "mq-Q2_K.gguf": _gguf("q2k", 100),
        "mmproj-mq.gguf": _gguf("mmproj", 50),
    },
    "org/nested-quant": {
        "config.json": json.dumps({"architectures": ["FakeForCausalLM"]}).encode(),
        "Q8_0/nq-Q8_0.gguf": _gguf("n8", 300),
        "Q4_K_M/nq-Q4_K_M.gguf": _gguf("n4", 200),
    },
    "org/three-cfg": {
        "config.json": json.dumps({"a": 1}).encode(),
        "generation_config.json": json.dumps({"b": 2}).encode(),
        "tokenizer_config.json": json.dumps({"c": 3}).encode(),
        "model.safetensors": b"\x00" * 64,
    },
    "org/bad-json": {
        "config.json": b"{not json",
        "model.safetensors": b"\x00" * 64,
    },
    "org/shard-model": {
        "config.json": json.dumps({"architectures": ["FakeForCausalLM"]}).encode(),
        "shard-Q8_0-00001-of-00002.gguf": _gguf("s1"),
        "shard-Q8_0-00002-of-00002.gguf": _gguf("s2"),
    },
}


class FakeHF:
    def __init__(self, repos=None):
        self.repos = REPOS if repos is None else repos
        self.requests = []
        self.overrides = {}
        self._srv = None
        self._thread = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._srv.server_address[1]}"

    def set_status(self, path: str, code: int) -> None:
        self.overrides[path] = code

    def start(self) -> "FakeHF":
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body=b"", ctype="application/octet-stream", extra=None):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self):
                u = urllib.parse.urlsplit(self.path)
                path = urllib.parse.unquote(u.path)
                outer.requests.append((path, dict(self.headers)))
                if path in outer.overrides:
                    return self._send(outer.overrides[path], b"override")
                parts = [p for p in path.split("/") if p]
                if parts[:2] == ["api", "models"] and len(parts) >= 6 and parts[4] == "tree":
                    repo = f"{parts[2]}/{parts[3]}"
                    files = outer.repos.get(repo)
                    if files is None:
                        return self._send(404, b"{}")
                    listing = [
                        {"type": "file", "path": n, "size": len(b)} for n, b in files.items()
                    ]
                    return self._send(200, json.dumps(listing).encode(), "application/json")
                if len(parts) >= 5 and parts[2] == "resolve":
                    repo = f"{parts[0]}/{parts[1]}"
                    fname = "/".join(parts[4:])
                    loc = "/api/resolve-cache/%s/%s" % (repo, urllib.parse.quote(fname))
                    return self._send(307, b"", extra={"Location": loc})
                if parts[:2] == ["api", "resolve-cache"] and len(parts) >= 5:
                    repo = f"{parts[2]}/{parts[3]}"
                    data = outer.repos.get(repo, {}).get("/".join(parts[4:]))
                    if data is None:
                        return self._send(404, b"missing")
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start = int(rng[6:].split("-")[0])
                        if start >= len(data):
                            return self._send(416, b"")
                        body = data[start:]
                        return self._send(
                            206, body,
                            extra={"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"},
                        )
                    return self._send(200, data)
                return self._send(404, b"no route")

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self._srv.daemon_threads = True
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()
            self._thread.join(timeout=5)
            self._srv = None
