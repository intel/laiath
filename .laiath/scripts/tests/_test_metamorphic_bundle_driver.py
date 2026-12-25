# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stub check of the bundle driver (V11). The stub is a loopback http.server."""
import copy
import json
import os
import re
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "workloads", "tests_e2e"))
import test_metamorphic_bundle as drv  # noqa: E402

CONTROL = ["<|im_end|>", "<|channel>", "<channel|>"]
ANSWERS = {drv.PROBES[0][1]: "blue", drv.PROBES[1][1]: "the moon",
           drv.PROBES[2][1]: "good morning everyone"}
SCHEMA = os.path.join(REPO, "laiath", "crates", "laiath-api", "src", "protocol", "openai", "schema.rs")


def make_stub(perturb=None, leak=None, finish="stop"):
    """perturb = X-Bundle-Relation tag whose body differs; leak = control text appended."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, ctype, body):
            b = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send("application/json",
                       json.dumps({"object": "list", "data": [{"id": "stub", "object": "model"}]}))

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            req = json.loads(self.rfile.read(n))
            tag = self.headers.get("X-Bundle-Relation", "")
            text = ANSWERS[req["messages"][0]["content"]]
            if tag == perturb:
                text = text + " extra"
            if leak:
                text = text + leak
            ct = len(text.split())
            usage = {"prompt_tokens": 5, "completion_tokens": ct, "total_tokens": 5 + ct}
            if req["stream"]:
                words = text.split()
                chunks = [{"choices": [{"index": 0, "delta": {"content": (" " if i else "") + w},
                                        "finish_reason": None}]} for i, w in enumerate(words)]
                chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
                chunks.append({"choices": [], "usage": usage})
                body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
                self._send("text/event-stream", body)
            else:
                self._send("application/json", json.dumps({
                    "id": "x", "object": "chat.completion", "created": 0, "model": "stub",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": finish}],
                    "usage": usage, "laiath_metrics": {}}))

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


@pytest.fixture
def stubs():
    made = []

    def mk(**kw):
        s, url = make_stub(**kw)
        made.append(s)
        return url
    yield mk
    for s in made:
        s.shutdown()
        s.server_close()


def _runs(url, spec=None):
    return drv.collect_runs(url, spec_off_url=spec)


def test_consistent_stub_accepted(stubs):
    url = stubs()
    assert drv.check_bundle(_runs(url, spec=url), CONTROL) == []


# relation -> tag the stub perturbs on the b side
@pytest.mark.parametrize("rel,tag", [("solo_vs_batched", "batched/b"), ("stream_vs_nonstream", "stream/b"),
                                     ("spec_on_vs_off", "spec_off/b"), ("prefix_hit_vs_miss", "prefix_hit/b"),
                                     ("run_vs_run", "run/b")])
def test_each_relation_perturbation_rejected(stubs, rel, tag):
    assert rel in drv.RELATIONS
    url = stubs(perturb=tag)
    fails = drv.check_bundle(_runs(url, spec=url), CONTROL)
    assert any(f.startswith(rel + " FAIL") for f in fails), fails


@pytest.mark.parametrize("tok", CONTROL)
def test_control_token_text_rejected(stubs, tok):
    url = stubs(leak=tok)
    fails = drv.check_bundle(_runs(url), CONTROL)
    assert any("control-token" in f and tok in f for f in fails), fails


def test_stop_position_probes(stubs):
    assert [n for _, _, n in drv.PROBES] == [1, 2, 3]
    ok = _runs(stubs())
    assert drv.check_bundle(ok, CONTROL) == []
    assert [r["completion_tokens"] for _, r in ok["probes"]] == [1, 2, 3]
    bad = copy.deepcopy(ok)
    bad["probes"][1][1]["finish_reason"] = "length"
    assert any("finish_reason" in f for f in drv.check_bundle(bad, CONTROL))
    bad = copy.deepcopy(ok)
    bad["probes"][2][1]["completion_tokens"] = 16
    assert any("completion_tokens" in f for f in drv.check_bundle(bad, CONTROL))


def _fields(struct):
    src = open(SCHEMA, encoding="utf-8").read()
    body = re.search(r"pub struct %s \{(.*?)\n\}" % struct, src, re.S).group(1)
    return set(re.findall(r"^\s*pub (\w+):", body, re.M))


def test_stub_bodies_from_real_handler(stubs):
    """Field sets from schema.rs: ChatCompletionResponse (:558), Choice (:569),
    ResponseMessage (:610), Usage (:706)."""
    url = stubs()
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(
        {"model": "stub", "messages": [{"role": "user", "content": drv.PROBES[0][1]}],
         "stream": False}).encode(), headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(req).read())
    top, choice = _fields("ChatCompletionResponse"), _fields("Choice")
    assert {"choices", "usage"} <= top and set(j) <= top, set(j) - top
    assert set(j["choices"][0]) <= choice
    assert set(j["choices"][0]["message"]) <= _fields("ResponseMessage")
    assert set(j["usage"]) <= _fields("Usage")
