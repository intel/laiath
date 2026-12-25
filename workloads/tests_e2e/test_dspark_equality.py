#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""AR-vs-DSpark greedy equality on MiniCPM-V-4.7-35B-A3B (ADR-008 stage 5).

The module is both the pytest file (`test_dspark_equality_16k_64`,
`test_dspark_equality_8k_256`) and the driver behind
`.laiath/tasks/10-09-minicpm-v4_7-35b-a3b-dspark-enable/scenarios/dspark_equality_run.sh`
(validation-testset V12 / V17 / V16):

    python test_dspark_equality.py --tokens 64 --ctx 16k [--max-ctx 37888]
    python test_dspark_equality.py --selftest

It boots laiath-api itself, TWICE per round (the two 20 GiB servers cannot be
resident together): first with `--dspark-draft <p> --dspark-block-size 15`,
then with the same argv where `--dspark-draft <p>` is replaced by `--no-dspark`.

Protocol (testset V12 comment block, plan.md s6 K9):
  * the AR run asks for `logprobs` with `top_logprobs=2`;
  * a divergence at token i is a NEAR_TIE when AR margin(i) < 0.05 nats AND the
    DSpark output at i is AR's top-2 alternative; anything else is a BUG;
  * on a NEAR_TIE both servers are re-prompted with prompt + AR tokens[0..=i]
    and the comparison resumes, at most 3 times (a 4th near-tie is a BUG);
  * after the solo pass an overlap pair (AR-routed greedy request via
    `extras{"engine.disable_mtp":"1"}`, plus a DSpark request issued while it
    streams) must each equal its solo output on the same DSpark server (a solo
    AR-routed request is issued there first as the AR reference).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from server_echo import echo_phase, echo_server_argv, server_env, wait_ready  # noqa: E402

MARGIN_NEAR_TIE = 0.05
MAX_RESYNCS = 3
BLOCK_SIZE = 15
PORT = int(os.environ.get("DSPARK_EQ_PORT", "18091"))
MODEL_ROOT = os.environ.get("LAIATH_MODEL_DIR", "")  # the model root; required unless both paths below are set
MODEL_DIR = os.path.join(MODEL_ROOT, "MiniCPM-V-4.7")
GGUF = os.environ.get("DSPARK_EQ_GGUF", MODEL_DIR + "/" + "MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf")
DRAFT = os.environ.get("DSPARK_EQ_DRAFT", MODEL_DIR + "/" + "MiniCPM-V-4.7-35B-A3B-DSpark-bf16.gguf")


def require_model_root() -> None:
    """Fail clearly when a model path would fall back to an unset LAIATH_MODEL_DIR."""
    if not MODEL_ROOT and not (os.environ.get("DSPARK_EQ_GGUF") and os.environ.get("DSPARK_EQ_DRAFT")):
        raise RuntimeError("LAIATH_MODEL_DIR is unset: set it to the model root "
                           "(or set both DSPARK_EQ_GGUF and DSPARK_EQ_DRAFT)")
REPO_ROOT = Path(os.environ["LAIATH_REPO_ROOT"]) if os.environ.get("LAIATH_REPO_ROOT") else Path(__file__).absolute().parents[2]
EXE = os.environ.get("DSPARK_EQ_EXE", str(REPO_ROOT / "laiath" / "target" / "release" / "laiath-api.exe"))
LOG_DIR = Path(os.environ.get("DSPARK_EQ_LOG_DIR", str(REPO_ROOT / "laiath")))
_ACCEPT_RE = re.compile(r"\[dspark\] request done: rounds=\d+ acceptance_lengths=\[([^\]]*)\]")


# --------------------------------------------------------------------------
# Pure classification (selftested without a server)
# --------------------------------------------------------------------------
def _tok_bytes(entry: dict) -> bytes:
    b = entry.get("bytes")
    if b is not None:
        return bytes(b)
    return str(entry.get("token", "")).encode("utf-8")


def parse_ar_tokens(content: list) -> list:
    """logprobs.content[] -> [{bytes, margin, alts:[bytes,..]}]; margin is
    top1-top2 logprob (inf when the server returned < 2 alternatives)."""
    out = []
    for e in content:
        tops = sorted(e.get("top_logprobs") or [], key=lambda t: -t.get("logprob", float("-inf")))
        margin = (tops[0]["logprob"] - tops[1]["logprob"]) if len(tops) >= 2 else float("inf")
        chosen = _tok_bytes(e)
        alts = [_tok_bytes(t) for t in tops if _tok_bytes(t) != chosen]
        out.append({"bytes": chosen, "margin": margin, "alts": alts})
    return out


def classify(ar: list, dspark: bytes):
    """Compare DSpark output bytes against the AR token list.
    Returns None (identical), or (index, "NEAR_TIE"|"BUG", margin)."""
    off = 0
    for i, t in enumerate(ar):
        n = len(t["bytes"])
        if dspark[off:off + n] == t["bytes"]:
            off += n
            continue
        rest = dspark[off:]
        top2 = any(a and rest.startswith(a) for a in t["alts"])
        kind = "NEAR_TIE" if (t["margin"] < MARGIN_NEAR_TIE and top2) else "BUG"
        return (i, kind, t["margin"])
    if len(dspark) > off:  # DSpark kept going past AR's budget: extra tokens are not comparable
        return None
    return None


_VERIFY_W_RE = re.compile(r"\[dspark\] verify_k=\d+ \(verify width (\d+)\)")


def parse_verify_width(log_text: str) -> int:
    """Verify width W from the engine's `[dspark] verify_k=K (verify width W)` line
    (lib.rs:1078). Missing -> raise: never fall back to BLOCK_SIZE (WP-P1a: W = K+1)."""
    m = _VERIFY_W_RE.search(log_text)
    if not m:
        raise RuntimeError("no `[dspark] verify_k=.. (verify width W)` line in the DSpark server log")
    return int(m.group(1))


def count_partial_rounds(log_text: str, width: int) -> int:
    """acceptance_lengths are bonus-inclusive (max W); a round is partial iff < W."""
    n = 0
    for m in _ACCEPT_RE.finditer(log_text):
        n += sum(1 for v in re.findall(r"\d+", m.group(1)) if int(v) < width)
    return n


def _selftest_stub_server() -> None:
    """Run the real request/parse path (same helpers Server uses) against a
    loopback http.server stub: /ready, /v1/models, /v1/chat/completions, /shutdown."""
    import http.server
    import requests

    seen = {"shutdown": 0, "body": None}
    top = [{"token": "a", "bytes": [97], "logprob": -0.1}, {"token": "b", "bytes": [98], "logprob": -0.13}]

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send({"ready": True} if self.path == "/ready" else {"data": [{"id": "stub-model"}]})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            if self.path == "/shutdown":
                seen["shutdown"] += 1
                return self._send({"ok": True})
            seen["body"] = json.loads(raw)
            self._send({"choices": [{"message": {"content": "a"},
                                     "logprobs": {"content": [{**top[0], "top_logprobs": top}]}}]})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        sess = _new_session(requests)
        model = fetch_model(sess, base)
        assert model == "stub-model"
        text, ch, _ = _text(post_chat(sess, base, model, _messages("hi", b""), 1, logprobs=True))
        ar = parse_ar_tokens((ch.get("logprobs") or {}).get("content") or [])
        assert text == "a" and ar[0]["bytes"] == b"a" and ar[0]["alts"] == [b"b"]
        assert abs(ar[0]["margin"] - 0.03) < 1e-9
        assert seen["body"]["top_logprobs"] == 2 and seen["body"]["model"] == "stub-model"
        post_shutdown(requests, base)
        assert seen["shutdown"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def selftest() -> int:
    mk = lambda s, m, alts: {"bytes": s, "margin": m, "alts": alts}  # noqa: E731
    ar = [mk(b"The", 3.0, [b"A"]), mk(b" cat", 0.01, [b" dog"]), mk(b" sat", 2.0, [b" ran"])]
    assert classify(ar, b"The cat sat") is None
    # stub NEAR_TIE: margin 0.01 < 0.05 and DSpark picked AR's top-2 (" dog")
    assert classify(ar, b"The dog sat") == (1, "NEAR_TIE", 0.01)
    # stub BUG: large margin at the divergence (K6 rollback-drift signature)
    assert classify(ar, b"The cat ran") == (2, "BUG", 2.0)
    # BUG: tiny margin but the DSpark token is NOT AR's top-2
    assert classify(ar, b"The pig sat")[1] == "BUG"
    # parse_ar_tokens: margin and alts from raw API shape
    p = parse_ar_tokens([{"token": "a", "bytes": [97], "logprob": -0.1,
                          "top_logprobs": [{"token": "a", "bytes": [97], "logprob": -0.1},
                                           {"token": "b", "bytes": [98], "logprob": -0.13}]}])
    assert abs(p[0]["margin"] - 0.03) < 1e-9 and p[0]["alts"] == [b"b"]
    assert count_partial_rounds("[dspark] request done: rounds=3 acceptance_lengths=[6, 6, 3]", 6) == 1
    assert count_partial_rounds("[dspark] request done: rounds=2 acceptance_lengths=[16, 9]", 16) == 1
    assert parse_verify_width("[dspark] verify_k=5 (verify width 6) block_size=15") == 6
    try:
        parse_verify_width("no line")
        raise AssertionError("missing verify width must raise")
    except RuntimeError:
        pass
    _selftest_stub_server()
    print("SELFTEST ok", flush=True)
    return 0


# --------------------------------------------------------------------------
# Server plumbing
# --------------------------------------------------------------------------
_ADMIN_FLAG = []  # session cache: [True|False] once probed


def exe_has_admin_flag() -> bool:
    """True when `EXE --help` lists --enable-admin (older binaries lack the flag)."""
    if not _ADMIN_FLAG:
        try:
            out = subprocess.run([EXE, "--help"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        _ADMIN_FLAG.append("--enable-admin" in out)
    return _ADMIN_FLAG[0]


def build_argv(max_ctx: int, ar: bool) -> list:
    require_model_root()
    args = ["--dspark-draft", DRAFT, "--dspark-block-size", str(BLOCK_SIZE),
            "--max-ctx", str(max_ctx), "--max-concurrent", "1", "--no-mtp"]
    if ar:
        i = args.index("--dspark-draft")
        args[i:i + 2] = ["--no-dspark"]
    if exe_has_admin_flag():
        args.append("--enable-admin")
    return [EXE, "--gguf", GGUF, "--host", "127.0.0.1", "--port", str(PORT)] + args


def _new_session(requests):
    s = requests.Session()
    s.trust_env = False
    return s


def fetch_model(sess, base: str) -> str:
    return sess.get(base + "/v1/models", timeout=30).json()["data"][0]["id"]


def post_shutdown(requests, base: str):
    return requests.post(base + "/shutdown", timeout=5, proxies={"http": None, "https": None})


def post_chat(sess, base, model, messages, max_tokens, *, logprobs=False, extras=None, stream=False):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": stream, "thinking": False}
    if logprobs:
        body.update(logprobs=True, top_logprobs=2)
    if extras:
        body["extras"] = extras
    return sess.post(base + "/v1/chat/completions", json=body, timeout=1800, stream=stream)


class Server:
    def __init__(self, ar: bool, max_ctx: int, tag: str):
        self.argv = build_argv(max_ctx, ar)
        self.log_path = LOG_DIR / f"dspark_equality_{tag}_server.log"
        self.base = f"http://127.0.0.1:{PORT}"

    def __enter__(self):
        import requests
        self._requests = requests
        echo_server_argv(self.argv)
        self._logf = open(self.log_path, "wb")
        t0 = time.time()
        self.proc = subprocess.Popen(self.argv, stdout=self._logf, stderr=subprocess.STDOUT,
                                     env=server_env(EXE, {**os.environ, "NO_PROXY": "127.0.0.1,localhost"}))
        if not wait_ready(self.base, self.proc, timeout=900):
            self.__exit__(None, None, None)
            raise RuntimeError(f"server not ready; see {self.log_path}")
        echo_phase("ready_" + self.log_path.stem, time.time() - t0)
        self.sess = _new_session(requests)
        self.model = fetch_model(self.sess, self.base)
        return self

    def __exit__(self, *exc):
        try:
            post_shutdown(self._requests, self.base)
        except Exception:
            pass
        for _ in range(60):
            if self.proc.poll() is not None:
                break
            time.sleep(1)
        if self.proc.poll() is None:
            self.proc.kill()
        self._logf.close()

    def log_text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def raise_if_dead(self, what: str, cause=None) -> None:
        rc = self.proc.poll()
        if rc is not None:
            tail = "".join(self.log_text().splitlines(keepends=True)[-15:])
            raise RuntimeError(f"server died during {what}: exit code {rc} "
                               f"(0x{rc & 0xFFFFFFFF:08X}); cause={cause!r}; "
                               f"full log {self.log_path}; tail:\n{tail}")

    def chat(self, messages, max_tokens, *, logprobs=False, extras=None, stream=False):
        try:
            return post_chat(self.sess, self.base, self.model, messages, max_tokens,
                             logprobs=logprobs, extras=extras, stream=stream)
        except Exception as e:
            time.sleep(2)  # let a crashing server finish exiting before polling
            self.raise_if_dead("chat request", e)
            raise


def _messages(prompt: str, prefix: bytes) -> list:
    m = [{"role": "user", "content": prompt}]
    if prefix:
        m.append({"role": "assistant", "content": prefix.decode("utf-8", errors="replace")})
    return m


def _text(resp) -> tuple:
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:400]}"
    d = resp.json()
    ch = d["choices"][0]
    feats = (d.get("laiath_metrics") or {}).get("features") or {}
    if isinstance(feats, str):
        feats = json.loads(feats)
    return ch["message"].get("content") or "", ch, feats


# --------------------------------------------------------------------------
# The equality run
# --------------------------------------------------------------------------
def run_equality(tokens: int, ctx: str, max_ctx: int = 37888) -> dict:
    prompts = json.loads((Path(__file__).absolute().parent.parent / "perf-sweep" / "prompts.json").read_text(encoding="utf-8"))
    prompt = prompts[ctx.upper()]["content"]
    res = dict(tokens=tokens, compared=0, bug=0, near_ties=0, margin_min=float("inf"),
               first_div=-1, overlap_bug=0, accepted=0, cycles=0, partial=0, chunk_count=0, chunk_size=-1)
    prefix = b""
    n_boot = 0
    while True:
        remaining = tokens - res["compared"]
        base_idx = res["compared"]
        n_boot += 1
        # DSpark boots first: its argv is the case's declared server.argv, and
        # validation_status.py checks the FIRST SERVER_ARGV line against it.
        with Server(False, max_ctx, f"dspark{n_boot}") as srv:
            dtext, _, feats = _text(srv.chat(_messages(prompt, prefix), remaining))
            d_bytes = dtext.encode("utf-8")
            res["accepted"] += feats.get("m5_mtp_accepted", 0) or 0
            res["cycles"] += feats.get("m5_cycles", 0) or 0
            res["chunk_count"] = max(res["chunk_count"], feats.get("prefill_chunk_count", 0) or 0)
            m_cs = re.search(r"\[prefill\] effective prefill_chunk_size = (\d+)", srv.log_text())
            if m_cs:
                res["chunk_size"] = int(m_cs.group(1))
            if not prefix:
                # Solo AR-routed reference on THIS server, before the overlap.
                # A DSpark server skips the paged pool (dflash2_dspark_pool_skip),
                # so AR-routed requests here take the non-paged fallback prefill,
                # a different path from the --no-dspark server's paged prefill.
                solo_ar_routed = _ar_routed_stream(srv, prompt, remaining)
                overlap_out = overlap_pair(srv, prompt, remaining)
            dlog = srv.log_text()
            res["partial"] += count_partial_rounds(dlog, parse_verify_width(dlog))
        with Server(True, max_ctx, f"ar{n_boot}") as srv:
            text, ch, _ = _text(srv.chat(_messages(prompt, prefix), remaining, logprobs=True))
            ar = parse_ar_tokens((ch.get("logprobs") or {}).get("content") or [])
            assert ar, "AR response carried no logprobs.content (top_logprobs=2 requested)"
            ar_bytes = b"".join(t["bytes"] for t in ar)
        if not prefix:
            # Overlap: each output must equal its solo output on the SAME DSpark
            # server (overlap AR-routed vs solo AR-routed; overlap DSpark vs solo
            # DSpark). Do not compare it with the --no-dspark AR (`ar_bytes`): that
            # server prefills through the paged path, so it is not the same path.
            solo0 = {"ar": solo_ar_routed, "dspark": d_bytes}
            res["overlap_bug"] = (int(overlap_out.get("ar") != solo0["ar"])
                                  + int(overlap_out.get("dspark") != solo0["dspark"]))
        # AR emits max_tokens+1 tokens (pre-existing scheduler semantics: the limit
        # is checked before the push, laiath-runtime/src/scheduler.rs:783, tolerated
        # by that file's own test at :1103); DSpark emits
        # exactly max_tokens. Compare only the first `remaining` (= max_tokens)
        # tokens of each side; DSpark bytes past AR's budget are ignored by classify().
        ar = ar[:remaining]
        res["margin_min"] = min([res["margin_min"]] + [t["margin"] for t in ar])
        div = classify(ar, d_bytes)
        if div is None:
            res["compared"] += len(ar)
            break
        i, kind, margin = div
        if res["first_div"] < 0:
            res["first_div"] = base_idx + i
        if kind == "BUG" or res["near_ties"] >= MAX_RESYNCS:
            res["bug"] += 1
            res["compared"] += i + 1
            break
        res["near_ties"] += 1
        res["compared"] += i + 1
        prefix += b"".join(t["bytes"] for t in ar[:i + 1])
        if res["compared"] >= tokens:
            break
    return res


def _ar_routed_stream(srv: Server, prompt: str, n: int, on_chunk=None) -> bytes:
    """Streamed AR-routed greedy request (engine.disable_mtp) -> output bytes.
    The solo reference and the overlap pair both use this one helper, so both run
    the same request shape."""
    r = srv.chat(_messages(prompt, b""), n, extras={"engine.disable_mtp": "1"}, stream=True)
    buf = b""
    for line in r.iter_lines():
        if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
            continue
        try:
            delta = json.loads(line[5:])["choices"][0].get("delta", {}).get("content") or ""
        except (ValueError, KeyError, IndexError):
            continue
        if delta:
            buf += delta.encode("utf-8")
            if on_chunk:
                on_chunk()
    return buf


def overlap_pair(srv: Server, prompt: str, n: int) -> dict:
    """AR-routed greedy request (engine.disable_mtp) streams; a DSpark request is
    issued once its first chunk arrives. Returns {"ar", "dspark"} output bytes;
    the caller compares each against its solo output on the same server."""
    out = {}
    err = []
    first_chunk = threading.Event()

    def ar_req():
        try:
            out["ar"] = _ar_routed_stream(srv, prompt, n, on_chunk=first_chunk.set)
        except Exception as e:  # surfaced below; never leave the main thread waiting
            err.append(e)
        finally:
            first_chunk.set()

    th = threading.Thread(target=ar_req)
    th.start()
    first_chunk.wait(timeout=1800)
    srv.raise_if_dead("overlap_pair AR-routed stream", err[0] if err else None)
    out["dspark"] = _text(srv.chat(_messages(prompt, b""), n))[0].encode("utf-8")
    th.join()
    srv.raise_if_dead("overlap_pair AR-routed stream", err[0] if err else None)
    if err:
        raise RuntimeError(f"overlap_pair AR-routed stream failed: {err[0]!r}; see {srv.log_path}")
    return out


def emit(r: dict) -> None:
    n = r["tokens"]
    print(f"EQUALITY tokens={n} first_divergence={r['first_div']}")
    print(f"EQUALITY tokens={n} compared={r['compared']}")
    print(f"EQUALITY tokens={n} bug_divergences={r['bug']}")
    print(f"EQUALITY near_ties={r['near_ties']} ar_margin_min={min(r['margin_min'], 9999.0):.4f}")
    print(f"EQUALITY overlap_pair bug_divergences={r['overlap_bug']}")
    mean = (r["accepted"] + r["cycles"]) / r["cycles"] if r["cycles"] else 0.0
    print(f"EQUALITY accept_len_mean={mean:.3f}")
    print(f"EQUALITY partial_accept_rounds={r['partial']}")
    print(f"EQUALITY prefill_chunk_size={r['chunk_size']}")
    print(f"EQUALITY dspark_prefill_chunk_count={r['chunk_count']}", flush=True)


def _ok(r: dict) -> bool:
    return r["bug"] == 0 and r["overlap_bug"] == 0 and r["compared"] == r["tokens"]


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-PERF-MINICPM-V47-35B-A3B-DSPARK')
def test_dspark_equality_16k_64():
    r = run_equality(64, "16k")
    emit(r)
    assert _ok(r), r
    assert r["partial"] >= 1, "vacuous: no partial-accept round, rollback path not exercised"


# laiath-marker-block
@pytest.mark.wl('ALL')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-PERF-MINICPM-V47-35B-A3B-DSPARK')
def test_dspark_equality_8k_256():
    r = run_equality(256, "8k")
    emit(r)
    assert _ok(r), r
    assert r["partial"] >= 1, "vacuous: no partial-accept round, rollback path not exercised"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--ctx", default="8k")
    ap.add_argument("--max-ctx", type=int)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.tokens:
        ap.error("--tokens required")
    default_ctx = {"1k": 4096}.get(a.ctx.lower(), 37888)  # V12 declares 4096, V17/V16 37888
    r = run_equality(a.tokens, a.ctx, a.max_ctx or default_ctx)
    emit(r)
    return 0 if _ok(r) else 1


if __name__ == "__main__":
    sys.exit(main())
