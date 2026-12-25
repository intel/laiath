#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Qwen4Moe MTP radix-hit parity (task 12-09-qwen4moe-mtp-radix, WP2).

Three jobs in one file:
  * pytest `test_q4m_mtp_radix_hit_parity`, `..._interleave_parity`, `..._multiturn_chat` and `..._multiturn_long` (run
    against a live Qwen4Moe server with MTP on);
  * `--selftest`: pure helpers, no server;
  * `--serve`: box runner. Boots laiath-api (MTP on), runs `pytest -q -s <nodeids>`, kills it:

      python test_q4m_mtp_radix.py --serve --gguf G --max-ctx N [--port P] [--log-dir D] \
          [--prefill-deterministic] [--mtp-k N] --pytest <nodeid> [<nodeid> ...]
"""
from __future__ import annotations

import argparse
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from server_echo import echo_phase, echo_server_argv, server_env, wait_ready  # noqa: E402

def repo_root_of(here: Path) -> Path:
    """Repo root = parent of `workloads/` (here = workloads/tests_e2e); pytest node ids are root-relative."""
    root = here.parent.parent
    assert (root / "workloads").is_dir(), f"no workloads/ under derived repo root {root}"
    return root


PYTEST_ROOT = repo_root_of(HERE)
REPO_ROOT = Path(os.environ["LAIATH_REPO_ROOT"]) if os.environ.get("LAIATH_REPO_ROOT") else PYTEST_ROOT
EXE = os.environ.get(
    "Q4M_RADIX_EXE",
    str(REPO_ROOT / "laiath" / "target" / "release" / ("laiath-api.exe" if os.name == "nt" else "laiath-api")),
)
DEFAULT_PORT = 18093
MAX_TOKENS = 128
LABEL = "8K"
# Server default prefill chunk (box rungs 4096, ...): `on_grid(snap)` is the G-NEW-AC partition test, a hit at a
# multiple of it keeps the cold run's chunk partition so its content is byte-judgeable.
PREFILL_CHUNK = 4096
PAGE = 64
ACCEPT_MARGIN = 0.05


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


def evidence_line(prompt, mtp_hit, mtp_matched, mtp_equal, ar_hit, ar_matched, ar_equal, mtp_draft_equal=True,
                  mtp_twin_equal=True, ar_twin_equal=True) -> str:
    return (f"Q4M_RADIX_PARITY prompt={prompt} mtp_hit={int(bool(mtp_hit))} mtp_matched={mtp_matched} "
            f"mtp_equal={int(bool(mtp_equal))} ar_hit={int(bool(ar_hit))} ar_matched={ar_matched} "
            f"ar_equal={int(bool(ar_equal))} mtp_draft_equal={int(bool(mtp_draft_equal))} "
            f"mtp_twin_equal={int(bool(mtp_twin_equal))} ar_twin_equal={int(bool(ar_twin_equal))}")


def floor64(n: int) -> int:
    return n // PAGE * PAGE


def accept_rate(f: dict) -> float:
    drafted = f.get("m5_mtp_drafted") or 0
    return (f.get("m5_mtp_accepted") or 0) / drafted if drafted else 0.0


def pooled_accept(a_h: int, d_h: int, a_c: int, d_c: int):
    """Pooled hit-vs-cold accept check: pH >= pC - 3 sigma (binomial); (0.0, False) when a side drafted nothing."""
    if d_h == 0 or d_c == 0:
        return 0.0, False
    p_h, p_c = a_h / d_h, a_c / d_c
    margin = 3 * math.sqrt(p_h * (1 - p_h) / d_h + p_c * (1 - p_c) / d_c)
    return margin, p_h >= p_c - margin


def accept_line(a_h: int, d_h: int, a_c: int, d_c: int, margin: float, ok: bool) -> str:
    return f"Q4M_RADIX_ACCEPT hit={a_h}/{d_h} cold={a_c}/{d_c} margin={margin:.4f} ok={int(ok)}"


def on_grid(snap: int) -> bool:
    return snap % PREFILL_CHUNK == 0


def draft_equal(f_a: dict, f_b: dict) -> bool:
    """True when drafted and accepted MTP counts match between two feature dicts."""
    return ((f_a.get("m5_mtp_drafted") or 0) == (f_b.get("m5_mtp_drafted") or 0)
            and (f_a.get("m5_mtp_accepted") or 0) == (f_b.get("m5_mtp_accepted") or 0))


def interleave_line(a_hit, a_matched, a_equal, a_draft_equal, b_hit, b_matched, b_equal, b_draft_equal,
                    a_twin_equal=True, b_twin_equal=True) -> str:
    return (f"Q4M_RADIX_INTERLEAVE a_hit={int(bool(a_hit))} a_matched={a_matched} a_equal={int(bool(a_equal))} "
            f"a_draft_equal={int(bool(a_draft_equal))} b_hit={int(bool(b_hit))} b_matched={b_matched} "
            f"b_equal={int(bool(b_equal))} b_draft_equal={int(bool(b_draft_equal))} "
            f"a_twin_equal={int(bool(a_twin_equal))} b_twin_equal={int(bool(b_twin_equal))}")


def evidence_text(line: str) -> str:
    """Leading newline ends a partial pytest progress line (`.`) so the evidence line starts at column 0."""
    return "\n" + line


def server_env_line(env) -> str:
    line = f"SERVER_ENV LAIATH_PREFILL_ONEDNN_DETERMINISTIC={env.get('LAIATH_PREFILL_ONEDNN_DETERMINISTIC', 'unset')}"
    if env.get("LAIATH_Q4M_MTP_K"):
        line += f"\nSERVER_ENV LAIATH_Q4M_MTP_K={env['LAIATH_Q4M_MTP_K']}"
    return line


ROUTE_RE = re.compile(r"\[q4m_mtp\] radix route=(\w+) reason=(\S+) matched=(\d+) snap_pos=(\d+) prompt_len=(\d+) "
                      r"head=(\S+)(?: reuse=(\d+) tail=([01]))?")
PUBLISH_RE = re.compile(r"\[q4m_mtp\] radix publish token_len=(\d+) n_blocks=(\d+) snaps=([0-9,]*) prompt_len=(\d+)")


def parse_route(line: str):
    """dict(route, reason, matched, snap_pos, prompt_len, head, reuse, tail) of a `radix route=` line, else None."""
    m = ROUTE_RE.search(line)
    if not m:
        return None
    return {"route": m.group(1), "reason": m.group(2), "matched": int(m.group(3)), "snap_pos": int(m.group(4)),
            "prompt_len": int(m.group(5)), "head": m.group(6), "reuse": int(m.group(7) or 0),
            "tail": int(m.group(8) or 0)}


def parse_publish(line: str):
    """dict(token_len, n_blocks, snaps, prompt_len) of a `radix publish token_len=` line, else None (also for skip)."""
    m = PUBLISH_RE.search(line)
    if not m:
        return None
    return {"token_len": int(m.group(1)), "n_blocks": int(m.group(2)),
            "snaps": [int(x) for x in m.group(3).split(",") if x], "prompt_len": int(m.group(4))}


SPLICE_RE = re.compile(r"\x1b\[|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def spliced(line: str, prefix: str) -> bool:
    """`prefix` is followed on the same line by the start of another log record (two writers interleaved)."""
    i = line.find(prefix)
    return i >= 0 and SPLICE_RE.search(line, i + len(prefix)) is not None


class LogTail:
    """Reads the lines a server log gained since `mark()` (the --serve runner owns the file, we only read it)."""

    def __init__(self, path):
        self.path = str(path)
        self.pos = 0

    def mark(self) -> None:
        self.pos = os.path.getsize(self.path)

    def new_lines(self) -> list:
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        return data.decode("utf-8", errors="replace").splitlines()

    def wait_new(self, prefix: str, timeout: float = 15.0) -> list:
        """New lines since the mark containing `prefix`; polls every 0.2 s until one appears or `timeout` passes."""
        end = time.time() + timeout
        while True:
            hit = [ln for ln in self.new_lines() if prefix in ln]
            if hit or time.time() >= end:
                return hit
            time.sleep(0.2)


def direct_flag(prev_pub: int, kv_matched: int, snap: int) -> bool:
    """The previous turn's decode-end rung was hit directly."""
    return prev_pub > 0 and kv_matched >= prev_pub and snap == prev_pub


def diverged_flag(prev_pub: int, kv_matched: int) -> bool:
    return prev_pub > 0 and kv_matched < prev_pub


def _tri(v) -> str:
    return "-" if v is None else str(int(bool(v)))


def turn_line(conv, turn, k, p, prev_pub, hit, kvm, snap, reuse, reprefill, head, tail, direct, diverged, pub,
              pub_has_end, drafted, accepted, acc_hit, acc_cold, draft_ok, grid, twin_equal, content_equal) -> str:
    """One `Q4M_RADIX_TURN` evidence line; `tail`, `acc_cold`, `draft_ok`, `twin_equal`, `content_equal` may be None (-)."""
    return (f"Q4M_RADIX_TURN conv={conv} turn={turn} k={k} p={p} prev_pub={prev_pub} hit={int(bool(hit))} "
            f"kv_matched={kvm} snap={snap} reuse={reuse} reprefill={reprefill} head={head} tail={_tri(tail)} "
            f"direct={int(bool(direct))} diverged={int(bool(diverged))} pub={pub} pub_has_end={int(bool(pub_has_end))} "
            f"drafted={drafted} accepted={accepted} acc_hit={acc_hit:.3f} "
            f"acc_cold={'-' if acc_cold is None else format(acc_cold, '.3f')} draft_ok={_tri(draft_ok)} "
            f"on_grid={int(bool(grid))} twin_equal={_tri(twin_equal)} content_equal={_tri(content_equal)}")


def conv_line(conv, turns, hits, exact, direct, judged) -> str:
    return f"Q4M_RADIX_CONV conv={conv} turns={turns} hits={hits} exact={exact} direct={direct} judged={judged}"


def text_variant(content: str, mode: str, tag: str) -> str:
    """A deterministic variant of a perf-sweep text with different token content (the perf-sweep texts are all
    prefixes of one code listing, so two keys alone would share their first thousands of tokens)."""
    lines = content.split("\n")
    n = len(lines)
    if mode == "fwd":
        out = lines
    elif mode == "rev":
        out = lines[::-1]
    elif mode == "rot":
        out = lines[n // 3:] + lines[:n // 3]
    elif mode == "eo":
        out = lines[0::2] + lines[1::2]
    else:
        raise ValueError(mode)
    return f"// {tag}\n" + "\n".join(out)


def junit_failures(xml_text: str) -> list:
    """Message (else text) of every <failure>/<error> element."""
    import xml.etree.ElementTree as ET
    out = []
    for el in ET.fromstring(xml_text).iter():
        if el.tag in ("failure", "error"):
            out.append(el.get("message") or (el.text or ""))
    return out


def serve_rc(pytest_rc: int, failures: list) -> int:
    """75 (not judgeable -> INCONCLUSIVE) only when every pytest failure is NOT-JUDGEABLE."""
    if pytest_rc == 1 and failures and all("NOT-JUDGEABLE" in m for m in failures):
        return 75
    return pytest_rc


def model_id_of(models_json: dict) -> str:
    """First served id of a `/v1/models` body, "" when absent."""
    try:
        return str(models_json["data"][0]["id"])
    except (KeyError, IndexError, TypeError):
        return ""


def served_model_id(base: str) -> str:
    """Served model id from `<base>/v1/models` ("" on any error; conftest then keeps its own default)."""
    import json
    import urllib.request
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback: never via a proxy
        with opener.open(f"{base}/v1/models", timeout=10) as r:
            return model_id_of(json.loads(r.read().decode("utf-8")))
    except Exception:
        return ""


def gguf_arch(path) -> str:
    """`general.architecture` of a GGUF v2/v3 header ("" when absent or unreadable); scans the first 64 KVs."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            f.read(4 + 8)
            (n_kv,) = struct.unpack("<Q", f.read(8))

            def rstr():
                (n,) = struct.unpack("<Q", f.read(8))
                return f.read(n)

            def skip(ty):
                if ty == 8:
                    rstr()
                elif ty == 9:
                    ety, n = struct.unpack("<IQ", f.read(12))
                    for _ in range(n):
                        skip(ety)
                else:
                    f.read(sizes[ty])

            for _ in range(min(n_kv, 64)):
                key = rstr()
                (ty,) = struct.unpack("<I", f.read(4))
                if key == b"general.architecture" and ty == 8:
                    return rstr().decode("utf-8", errors="replace")
                skip(ty)
    except (OSError, KeyError, struct.error):
        return ""
    return ""


def build_serve_argv(exe, gguf, port, max_ctx, enable_admin=False) -> list:
    # Order is fixed: testset F1-F3 match `SERVER_ARGV --gguf G --port P --max-concurrent 1 --max-ctx N`.
    argv = [str(exe), "--gguf", str(gguf), "--port", str(port), "--max-concurrent", "1", "--max-ctx", str(max_ctx)]
    if enable_admin:
        argv.append("--enable-admin")
    # This test asserts the Solo-only `[q4m_mtp] radix route=` line: priority scheduling (the default) would
    # move Qwen4Moe MTP at --max-concurrent 1 to the scheduler route, so the Solo route is kept explicitly.
    argv.append("--priority-scheduling=false")
    return argv


def grep_lines(text: str, prefix: str) -> list:
    return [ln for ln in text.splitlines() if prefix in ln]


def first_line(text: str, prefix: str):
    """First line containing prefix, else None."""
    return next((ln for ln in text.splitlines() if prefix in ln), None)


# --------------------------------------------------------------------------
# pytest
# --------------------------------------------------------------------------
try:
    import pytest
except ImportError:  # --selftest / --serve need no pytest import of their own
    pytest = None

if pytest is not None:
    def _greedy_post(sess, url, model_id, prompt, extras, messages=None):
        # Same body/feature-trace shape as test_perf_sweep._post_messages, plus top_k 1.
        body = {"model": model_id, "messages": messages or [{"role": "user", "content": prompt}],
                "max_tokens": MAX_TOKENS, "temperature": 0.0, "top_k": 1, "stream": False,
                "thinking": False, "extras": dict(extras)}
        resp = sess.post(f"{url}/v1/chat/completions", json=body, timeout=1800)
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:500]}"
        data = resp.json()
        feats = data.get("laiath_metrics", {}).get("features", {})
        if isinstance(feats, str):
            import json
            feats = json.loads(feats)
        return data, feats

    @pytest.mark.wl('PERF-SWEEP')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.model('server-bound')
    @pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode'])
    def test_q4m_mtp_radix_hit_parity(base_url):
        import requests
        import test_perf_sweep as tps

        sess = requests.Session()
        sess.trust_env = False
        url = base_url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        r = sess.get(f"{url}/ready", timeout=30)
        assert r.ok and r.json().get("ready"), f"server not ready: {r.text}"
        model_id = sess.get(f"{url}/v1/models", timeout=10).json()["data"][0]["id"]

        base = tps._load_prompts()[LABEL]["content"]
        prompt = "// q4m-mtp-radix-parity 8K PARITY\n" + base

        def run(extras):
            d, f = _greedy_post(sess, url, model_id, prompt, extras)
            return d["choices"][0]["message"]["content"], f, d.get("usage", {}).get("prompt_tokens", 0)

        c1, f1, ptok = run({"engine.disable_radix": "true"})
        assert ptok > 0, "prompt_tokens is 0"
        assert not f1.get("m2_radix_hit"), f"R1 unexpected radix hit: {f1}"
        assert (f1.get("m5_mtp_drafted") or 0) > 0, f"R1 MTP not drafting: {f1}"

        c1b, f1b, _ = run({"engine.disable_radix": "true"})
        assert not f1b.get("m2_radix_hit"), f"R1b unexpected radix hit: {f1b}"

        c2, f2, _ = run({})
        assert not f2.get("m2_radix_hit"), f"R2 unexpected radix hit: {f2}"

        c3, f3, _ = run({"engine.radix_fullprompt_hit": "true"})
        m3 = f3.get("m2_radix_matched_tokens") or 0
        assert f3.get("m2_radix_hit"), f"R3 no radix hit: {f3}"
        assert 0 < m3 < ptok, f"R3 matched={m3} prompt_tokens={ptok}"
        assert (f3.get("m5_mtp_drafted") or 0) > 0, f"R3 MTP not drafting: {f3}"

        c4, f4, _ = run({"engine.disable_mtp": "1", "engine.disable_radix": "true"})
        assert not f4.get("m2_radix_hit"), f"R4 unexpected radix hit: {f4}"

        c4b, f4b, _ = run({"engine.disable_mtp": "1", "engine.disable_radix": "true"})
        assert not f4b.get("m2_radix_hit"), f"R4b unexpected radix hit: {f4b}"

        c5, f5, _ = run({"engine.disable_mtp": "1", "engine.radix_fullprompt_hit": "true"})
        m5 = f5.get("m2_radix_matched_tokens") or 0
        assert f5.get("m2_radix_hit"), f"R5 no radix hit: {f5}"

        mtp_equal = c1 == c2 == c3
        ar_equal = c4 == c5
        mtp_draft_equal = draft_equal(f1, f3)
        mtp_twin_equal = (c1 == c1b) and draft_equal(f1, f1b)
        ar_twin_equal = c4 == c4b
        print(evidence_text(evidence_line(ptok, True, m3, mtp_equal, True, m5, ar_equal, mtp_draft_equal,
                                          mtp_twin_equal, ar_twin_equal)), flush=True)
        for name, a, b in (("R1/R2", c1, c2), ("R1/R3", c1, c3), ("R4/R5", c4, c5),
                           ("R1/R1b", c1, c1b), ("R4/R4b", c4, c4b)):
            d = first_diff(a, b)
            if d:
                print(f"Q4M_RADIX_PARITY MISMATCH {name} offset={d[0]} left={d[1]!r} right={d[2]!r}", flush=True)
        if not (mtp_twin_equal and ar_twin_equal):
            print(f"Q4M_RADIX_PARITY NOT-JUDGEABLE mtp_twin_equal={int(mtp_twin_equal)} "
                  f"ar_twin_equal={int(ar_twin_equal)}", flush=True)
            pytest.fail("NOT-JUDGEABLE: radix-off repeats differ on this boot (G-NEW-AD)")
        assert mtp_equal, "MTP content differs between cold / miss / radix-hit"
        assert ar_equal, "AR content differs between cold / radix-hit"
        assert mtp_draft_equal, f"MTP drafted/accepted differ cold vs radix-hit: {f1} vs {f3}"
        print("Q4M_RADIX_PARITY PASS", flush=True)

    @pytest.mark.wl('PERF-SWEEP')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.model('server-bound')
    @pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode'])
    def test_q4m_mtp_radix_interleave_parity(base_url):
        import requests
        import test_perf_sweep as tps

        sess = requests.Session()
        sess.trust_env = False
        url = base_url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        r = sess.get(f"{url}/ready", timeout=30)
        assert r.ok and r.json().get("ready"), f"server not ready: {r.text}"
        model_id = sess.get(f"{url}/v1/models", timeout=10).json()["data"][0]["id"]

        base = tps._load_prompts()[LABEL]["content"]
        prompts = {"A": "// q4m-mtp-radix-interleave A alpha 8K\n" + base,
                   "B": "// q4m-mtp-radix-interleave B bravo 8K\n" + base}

        def run(key, extras):
            d, f = _greedy_post(sess, url, model_id, prompts[key], extras)
            return d["choices"][0]["message"]["content"], f, d.get("usage", {}).get("prompt_tokens", 0)

        cold = {"engine.disable_radix": "true"}
        a0, fa0, pa = run("A", cold)
        b0, fb0, pb = run("B", cold)
        assert pa > 4096 and pb > 4096, f"prompt_tokens A={pa} B={pb} must exceed 4096"
        for n, f in (("A0", fa0), ("B0", fb0)):
            assert not f.get("m2_radix_hit"), f"{n} unexpected radix hit: {f}"
            assert (f.get("m5_mtp_drafted") or 0) > 0, f"{n} MTP not drafting: {f}"
        a0b, fa0b, _ = run("A", cold)
        b0b, fb0b, _ = run("B", cold)
        for n, f in (("A0b", fa0b), ("B0b", fb0b)):
            assert not f.get("m2_radix_hit"), f"{n} unexpected radix hit: {f}"
            assert (f.get("m5_mtp_drafted") or 0) > 0, f"{n} MTP not drafting: {f}"
        run("A", {})
        run("B", {})
        hitx = {"engine.radix_fullprompt_hit": "true"}
        a2, fa2, _ = run("A", hitx)
        b2, fb2, _ = run("B", hitx)

        ma = fa2.get("m2_radix_matched_tokens") or 0
        mb = fb2.get("m2_radix_matched_tokens") or 0
        a_hit, b_hit = bool(fa2.get("m2_radix_hit")), bool(fb2.get("m2_radix_hit"))
        a_eq, b_eq = a2 == a0, b2 == b0
        a_de, b_de = draft_equal(fa0, fa2), draft_equal(fb0, fb2)
        a_tw = (a0 == a0b) and draft_equal(fa0, fa0b)
        b_tw = (b0 == b0b) and draft_equal(fb0, fb0b)
        print(evidence_text(interleave_line(a_hit, ma, a_eq, a_de, b_hit, mb, b_eq, b_de, a_tw, b_tw)), flush=True)
        for name, x, y in (("A0/A2", a0, a2), ("B0/B2", b0, b2), ("A0/A0b", a0, a0b), ("B0/B0b", b0, b0b)):
            d = first_diff(x, y)
            if d:
                print(f"Q4M_RADIX_INTERLEAVE MISMATCH {name} offset={d[0]} left={d[1]!r} right={d[2]!r}", flush=True)
        assert a_hit and 0 < ma < pa, f"A2 hit={a_hit} matched={ma} prompt_tokens={pa}: {fa2}"
        assert b_hit and 0 < mb < pb, f"B2 hit={b_hit} matched={mb} prompt_tokens={pb}: {fb2}"
        if not (a_tw and b_tw):
            print(f"Q4M_RADIX_INTERLEAVE NOT-JUDGEABLE a_twin_equal={int(a_tw)} b_twin_equal={int(b_tw)}", flush=True)
            pytest.fail("NOT-JUDGEABLE: radix-off repeats differ on this boot (G-NEW-AD)")
        assert a_eq, "A2 content differs from A0"
        assert b_eq, "B2 content differs from B0"
        assert a_de, f"A2 drafted/accepted differ from A0: {fa0} vs {fa2}"
        assert b_de, f"B2 drafted/accepted differ from B0: {fb0} vs {fb2}"
        print("Q4M_RADIX_INTERLEAVE PASS", flush=True)

    def _raw_post(sess, url, model_id, text, extras):
        """Raw-text completion (no chat template): `/v1/completions` with `raw_prompt`; returns (text, feats, usage)."""
        body = {"model": model_id, "prompt": text, "raw_prompt": True, "max_tokens": MAX_TOKENS,
                "temperature": 0.0, "top_k": 1, "stream": False, "extras": dict(extras)}
        resp = sess.post(f"{url}/v1/completions", json=body, timeout=1800)
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:500]}"
        data = resp.json()
        feats = data.get("laiath_metrics", {}).get("features", {})
        if isinstance(feats, str):
            import json
            feats = json.loads(feats)
        assert isinstance(feats, dict) and feats, f"/v1/completions returned no laiath_metrics.features: {str(data)[:300]}"
        return data["choices"][0]["text"], feats, data.get("usage", {})

    class _Conv:
        def __init__(self, cid, msgs=None):
            self.id = cid
            self.msgs = list(msgs or [])
            self.prev_pub = 0
            self.turns = self.hits = self.exact = self.direct = self.judged = 0
            self.last_p = self.last_snap = self.last_kvm = 0

        def line(self) -> str:
            return conv_line(self.id, self.turns, self.hits, self.exact, self.direct, self.judged)

    class _Runner:
        """Runs conversation turns against one booted server and judges each one (WP1 rev 5 D5-D7)."""

        def __init__(self, base_url):
            import requests
            self.sess = requests.Session()
            self.sess.trust_env = False
            url = base_url.rstrip("/")
            if url.endswith("/v1"):
                url = url[:-3]
            self.url = url
            r = self.sess.get(f"{url}/ready", timeout=30)
            assert r.ok and r.json().get("ready"), f"server not ready: {r.text}"
            self.model_id = self.sess.get(f"{url}/v1/models", timeout=10).json()["data"][0]["id"]
            log = os.environ.get("Q4M_RADIX_SERVER_LOG")
            assert log, "Q4M_RADIX_SERVER_LOG not set (run through --serve)"
            self.log = LogTail(log)
            self.k = int(os.environ.get("Q4M_RADIX_MTP_K", "1"))
            self.direct_total = 0
            self.pool_h = [0, 0]  # accepted, drafted (hit turns, radix on)
            self.pool_c = [0, 0]  # same, radix-off reference

        def chat(self, msgs):
            msgs = [dict(m) for m in msgs]

            def post(extras):
                d, f = _greedy_post(self.sess, self.url, self.model_id, None, extras, messages=msgs)
                return d["choices"][0]["message"]["content"], f, d.get("usage", {})
            return post

        def raw(self, text):
            def post(extras):
                return _raw_post(self.sess, self.url, self.model_id, text, extras)
            return post

        def chat_turn(self, conv, user_text, expect_hit):
            conv.msgs.append({"role": "user", "content": user_text})
            reply = self.turn(conv, self.chat(conv.msgs), expect_hit)
            conv.msgs.append({"role": "assistant", "content": reply})
            return reply

        def finish_accept(self):
            margin, ok = pooled_accept(*self.pool_h, *self.pool_c)
            print(evidence_text(accept_line(*self.pool_h, *self.pool_c, margin, ok)), flush=True)
            assert ok, (f"pooled accept {self.pool_h[0]}/{self.pool_h[1]} below cold "
                        f"{self.pool_c[0]}/{self.pool_c[1]} - {margin:.4f}")

        def turn(self, conv, post, expect_hit):
            """H (radix on) then, for a turn with an entry to hit, C (radix off) and, on the 4096 grid, the twin Cb."""
            conv.turns += 1
            n = conv.turns
            tag = f"conv={conv.id} turn={n}"
            self.log.mark()
            h, fh, uh = post({})
            route_ln = self.log.wait_new("[q4m_mtp] radix route=")
            pub_ln = self.log.wait_new("[q4m_mtp] radix publish")
            assert route_ln, f"{tag}: log line missing: [q4m_mtp] radix route="
            assert pub_ln, f"{tag}: log line missing: [q4m_mtp] radix publish"
            route, pub = parse_route(route_ln[-1]), parse_publish(pub_ln[-1])
            for got, ln, pfx in ((route, route_ln[-1], "[q4m_mtp] radix route="),
                                 (pub, pub_ln[-1], "[q4m_mtp] radix publish")):
                assert got or not spliced(ln, pfx), f"{tag}: log line interleaved (two writers on one line): {ln!r}"
            assert route, f"{tag}: unparsable route line {route_ln[-1]!r}"
            assert pub, f"{tag}: publish line missing or skipped: {pub_ln[-1]!r}"
            p, ctok = uh.get("prompt_tokens", 0), uh.get("completion_tokens", 0)
            hit = bool(fh.get("m2_radix_hit"))
            snap = fh.get("m2_radix_matched_tokens") or 0
            kvm = fh.get("m2_radix_kv_matched_tokens") or 0
            reprefill = fh.get("m2_radix_replayed_tokens") or 0
            head = route["head"]
            reuse = route["reuse"]
            tail = route["tail"] if hit else None
            prev_pub = conv.prev_pub
            direct, diverged = direct_flag(prev_pub, kvm, snap), diverged_flag(prev_pub, kvm)
            grid = hit and on_grid(snap)
            c = fc = cb = fcb = None
            twin = content_eq = None
            if expect_hit:
                c, fc, _ = post({"engine.disable_radix": "true"})
                if grid:
                    cb, fcb, _ = post({"engine.disable_radix": "true"})
                    twin = (c == cb) and draft_equal(fc, fcb)
                    content_eq = h == c
            if expect_hit:
                self.pool_h[0] += fh.get("m5_mtp_accepted") or 0
                self.pool_h[1] += fh.get("m5_mtp_drafted") or 0
                self.pool_c[0] += fc.get("m5_mtp_accepted") or 0
                self.pool_c[1] += fc.get("m5_mtp_drafted") or 0
            acc_hit = accept_rate(fh)
            acc_cold = accept_rate(fc) if fc is not None else None
            draft_ok = None if acc_cold is None else acc_hit >= acc_cold - ACCEPT_MARGIN
            pub_has_end = pub["token_len"] in pub["snaps"]
            print(evidence_text(turn_line(conv.id, n, self.k, p, prev_pub, hit, kvm, snap, reuse, reprefill, head, tail,
                                          direct, diverged, pub["token_len"], pub_has_end,
                                          fh.get("m5_mtp_drafted") or 0, fh.get("m5_mtp_accepted") or 0,
                                          acc_hit, acc_cold, draft_ok, grid, twin, content_eq)), flush=True)
            conv.hits += int(hit)
            conv.exact += int(hit and head == "exact")
            conv.direct += int(direct)
            conv.judged += int(twin is not None)
            self.direct_total += int(direct)
            conv.last_p, conv.last_snap, conv.last_kvm = p, snap, kvm
            conv.prev_pub = pub["token_len"]
            if expect_hit:
                assert hit, f"{tag}: no radix hit: {fh}; route {route}"
                assert head == "exact", f"{tag}: head={head} (want exact); route {route}"
                assert snap <= kvm, f"{tag}: snap {snap} > kv_matched {kvm}"
                assert reprefill == p - snap, f"{tag}: reprefill {reprefill} != p - snap = {p - snap}"
                assert reuse == max(floor64(kvm), snap), f"{tag}: reuse {reuse} != max(floor64({kvm}), {snap})"
                if kvm >= prev_pub > 0:
                    assert snap == prev_pub, f"{tag}: kv_matched {kvm} >= prev_pub {prev_pub} but snap {snap}"
                assert (fh.get("m5_mtp_drafted") or 0) > 0, f"{tag}: H MTP not drafting: {fh}"
                assert (fc.get("m5_mtp_drafted") or 0) > 0, f"{tag}: C MTP not drafting: {fc}"
            assert pub["token_len"] > p, f"{tag}: publish token_len {pub['token_len']} <= p {p}"
            assert pub["token_len"] <= p + ctok, f"{tag}: publish token_len {pub['token_len']} > p + completion {p + ctok}"
            assert pub_has_end, f"{tag}: publish snaps {pub['snaps']} lack the decode-end rung {pub['token_len']}"
            if twin is not None:
                if not twin:
                    print(f"Q4M_RADIX_MULTITURN NOT-JUDGEABLE twin_equal=0 {tag}", flush=True)
                    pytest.fail(f"NOT-JUDGEABLE: radix-off repeats differ at {tag} (G-NEW-AD)")
                d = first_diff(h, c)
                if d:
                    print(f"Q4M_RADIX_MULTITURN MISMATCH H/C {tag} offset={d[0]} left={d[1]!r} right={d[2]!r}", flush=True)
                assert content_eq, f"{tag}: content differs between radix-hit and cold"
            return h

    _Q = "\n\nQuestion: In two sentences, what does the text above do?"

    @pytest.mark.wl('PERF-SWEEP')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.model('server-bound')
    @pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode'])
    def test_q4m_mtp_radix_multiturn_chat(base_url):
        import test_perf_sweep as tps

        r = _Runner(base_url)
        P = tps._load_prompts()

        def v(key, mode, tag):
            return text_variant(P[key]["content"], mode, tag) + _Q

        a, b = _Conv("a"), _Conv("b")
        a_txt = [v(LABEL, "fwd", "q4m-mt a turn 1"), v("2K", "fwd", "q4m-mt a turn 2"), v("4K", "fwd", "q4m-mt a turn 3")]
        b_txt = [v(LABEL, "rev", "q4m-mt b turn 1"), v("2K", "rev", "q4m-mt b turn 2"), v("4K", "rev", "q4m-mt b turn 3")]
        for i in range(3):  # a1 b1 a2 b2 a3 b3: two different conversations interleaved
            r.chat_turn(a, a_txt[i], expect_hit=i > 0)
            r.chat_turn(b, b_txt[i], expect_hit=i > 0)
        assert a.last_p > 8192, f"a turn 3 p={a.last_p} must exceed 8192"

        # Shared system prompt, different questions: s1 publishes, s2 hits the shared prefix (4096 chunk-end rung).
        system = {"role": "system", "content": text_variant(P[LABEL]["content"], "rot", "q4m-mt shared system")}
        s1, s2 = _Conv("s1", [system]), _Conv("s2", [system])
        r.chat_turn(s1, "Q-one: name the first function defined in the code above.", expect_hit=False)
        assert s1.last_p > 4096 + PAGE, f"s1 p={s1.last_p} must exceed {4096 + PAGE}"
        r.chat_turn(s2, "Z-two: how many classes are defined in the code above?", expect_hit=True)
        assert s2.last_snap == 4096, f"s2 turn 1 snap={s2.last_snap} (want the 4096 chunk-end rung of the shared prefix)"
        r.chat_turn(s1, "Next: name the last function in the code above.", expect_hit=True)
        r.chat_turn(s2, "Next: is there any error handling in the code above?", expect_hit=True)

        # Raw continuation: turn 2 = turn-1 text + its exact reply + new text, no template.
        rc = _Conv("r")
        t1 = text_variant(P["1K"]["content"], "fwd", "q4m-mt raw r") + "\n"
        reply = r.turn(rc, r.raw(t1), expect_hit=False)
        t2 = t1 + reply + "\n\nQuestion: list three facts from the text above.\n"
        r.turn(rc, r.raw(t2), expect_hit=True)
        assert rc.direct == 1, (f"r turn 2 is not a direct hit of the decode-end rung: kv_matched={rc.last_kvm} "
                                f"prev_pub={rc.prev_pub} snap={rc.last_snap}")

        for cv in (a, b, s1, s2, rc):
            print(evidence_text(cv.line()), flush=True)
        assert r.direct_total >= 1, "no direct=1 turn in this run"
        r.finish_accept()
        print("Q4M_RADIX_MULTITURN PASS", flush=True)

    @pytest.mark.wl('PERF-SWEEP')
    @pytest.mark.suite(['Nightly'])
    @pytest.mark.tier('e2e')
    @pytest.mark.status('active')
    @pytest.mark.needs_gpu('inference')
    @pytest.mark.model('server-bound')
    @pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode'])
    def test_q4m_mtp_radix_multiturn_long(base_url):
        import test_perf_sweep as tps

        r = _Runner(base_url)
        P = tps._load_prompts()

        def v(key, mode, tag):
            return text_variant(P[key]["content"], mode, tag) + _Q

        l_conv, m_conv = _Conv("l"), _Conv("m")
        l_txt = [v(LABEL, "fwd", "q4m-mt l turn 1"), v(LABEL, "rev", "q4m-mt l turn 2"),
                 v(LABEL, "rot", "q4m-mt l turn 3"), v(LABEL, "eo", "q4m-mt l turn 4")]
        m_txt = [v(LABEL, "eo", "q4m-mt m turn 1"), v("2K", "fwd", "q4m-mt m turn 2"), v("2K", "rev", "q4m-mt m turn 3")]
        order = [(l_conv, 0), (m_conv, 0), (l_conv, 1), (m_conv, 1), (l_conv, 2), (m_conv, 2), (l_conv, 3)]
        for cv, i in order:  # l1 m1 l2 m2 l3 m3 l4
            r.chat_turn(cv, (l_txt if cv is l_conv else m_txt)[i], expect_hit=i > 0)
        assert l_conv.last_p >= 20000, f"l turn 4 p={l_conv.last_p} must reach 20000"
        for cv in (l_conv, m_conv):
            print(evidence_text(cv.line()), flush=True)
        assert r.direct_total >= 1, "no direct=1 turn in this run"
        r.finish_accept()
        print("Q4M_RADIX_MULTITURN_LONG PASS", flush=True)


# --------------------------------------------------------------------------
# --selftest
# --------------------------------------------------------------------------
def selftest() -> int:
    assert first_diff("abc", "abc") is None
    d = first_diff("abcdef", "abXdef")
    assert d == (2, "cdef", "Xdef"), d
    d = first_diff("abc", "abcd")
    assert d == (3, "", "d"), d
    d = first_diff("a" * 200, "a" * 100 + "b" + "a" * 99)
    assert d[0] == 100 and len(d[1]) == 80 and len(d[2]) == 80, d
    line = evidence_line(8123, True, 8064, True, True, 8064, False)
    assert line == ("Q4M_RADIX_PARITY prompt=8123 mtp_hit=1 mtp_matched=8064 mtp_equal=1 "
                    "ar_hit=1 ar_matched=8064 ar_equal=0 mtp_draft_equal=1 mtp_twin_equal=1 ar_twin_equal=1"), line
    assert evidence_line(8123, True, 8064, True, True, 8064, False, False).endswith(
        " mtp_draft_equal=0 mtp_twin_equal=1 ar_twin_equal=1")
    assert evidence_line(8123, True, 8064, True, True, 8064, True, True, mtp_twin_equal=False).endswith(
        " mtp_twin_equal=0 ar_twin_equal=1")
    il = interleave_line(True, 8000, True, True, True, 7900, False, False)
    assert il == ("Q4M_RADIX_INTERLEAVE a_hit=1 a_matched=8000 a_equal=1 a_draft_equal=1 "
                  "b_hit=1 b_matched=7900 b_equal=0 b_draft_equal=0 a_twin_equal=1 b_twin_equal=1"), il
    assert interleave_line(True, 8000, True, True, True, 7900, True, True, b_twin_equal=False).endswith(
        " a_twin_equal=1 b_twin_equal=0")
    assert re.search(r"^Q4M_RADIX_INTERLEAVE a_hit=1 ", "." + evidence_text(il), re.M) is not None
    # positive control: the glued form the box printed (progress dot + line) must fail the column-0 pattern
    assert re.search(r"^Q4M_RADIX_INTERLEAVE a_hit=1 ", "." + il, re.M) is None
    assert server_env_line({"LAIATH_PREFILL_ONEDNN_DETERMINISTIC": "1"}) == \
        "SERVER_ENV LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1"
    assert server_env_line({}) == "SERVER_ENV LAIATH_PREFILL_ONEDNN_DETERMINISTIC=unset"
    ke = server_env_line({"LAIATH_PREFILL_ONEDNN_DETERMINISTIC": "1", "LAIATH_Q4M_MTP_K": "2"})
    assert ke == "SERVER_ENV LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1\nSERVER_ENV LAIATH_Q4M_MTP_K=2", ke
    assert re.search(r"^SERVER_ENV LAIATH_Q4M_MTP_K=2$", ke, re.M) and re.search(
        r"^SERVER_ENV LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1$", ke, re.M)
    # positive control: no K line without the env entry
    assert "MTP_K" not in server_env_line({"LAIATH_PREFILL_ONEDNN_DETERMINISTIC": "1"})
    assert serve_rc(0, []) == 0
    assert serve_rc(1, ["NOT-JUDGEABLE: x"]) == 75
    # positive control: a real failure next to a not-judgeable one must win
    assert serve_rc(1, ["NOT-JUDGEABLE: x", "AssertionError: R3 no radix hit"]) == 1
    assert serve_rc(1, []) == 1
    assert serve_rc(2, ["NOT-JUDGEABLE: x"]) == 2
    xml1 = ('<testsuite><testcase name="a"><failure message="NOT-JUDGEABLE: a">t</failure></testcase>'
            '<testcase name="b"/></testsuite>')
    assert junit_failures(xml1) == ["NOT-JUDGEABLE: a"], junit_failures(xml1)
    assert junit_failures('<testsuite><testcase name="c"><error message="E"/></testcase></testsuite>') == ["E"]
    assert draft_equal({"m5_mtp_drafted": 5, "m5_mtp_accepted": 3}, {"m5_mtp_drafted": 5, "m5_mtp_accepted": 3})
    # positive control: a differing accepted count must be flagged
    assert not draft_equal({"m5_mtp_drafted": 5, "m5_mtp_accepted": 3}, {"m5_mtp_drafted": 5, "m5_mtp_accepted": 2})
    argv = build_serve_argv("/x/laiath-api", "/m/g.gguf", 18093, 12288)
    assert argv[1:] == ["--gguf", "/m/g.gguf", "--port", "18093", "--max-concurrent", "1",
                        "--max-ctx", "12288", "--priority-scheduling=false"], argv
    assert "--no-mtp" not in argv
    assert build_serve_argv("/x/laiath-api", "/m/g.gguf", 18093, 12288, enable_admin=True)[-2:] == [
        "--enable-admin", "--priority-scheduling=false"]
    assert grep_lines("a\n[q4m_mtp] radix x\nb", "[q4m_mtp] radix ") == ["[q4m_mtp] radix x"]
    assert repo_root_of(HERE) == PYTEST_ROOT and (PYTEST_ROOT / "workloads" / "tests_e2e").is_dir()
    assert first_line("a\n[q4m_mtp] route=mtp x\n[q4m_mtp] route=mtp y", "[q4m_mtp] route=") == "[q4m_mtp] route=mtp x"
    assert first_line("a", "[q4m_mtp] head_pool ") is None
    # positive control: the radix line must not satisfy the route reprint
    assert first_line("[q4m_mtp] radix route=hit", "[q4m_mtp] route=") is None
    # positive control: a dir without workloads/ beneath its grandparent must be rejected
    try:
        repo_root_of(HERE / "nonexistent" / "x")
    except AssertionError:
        pass
    else:
        raise AssertionError("repo_root_of accepted a bogus root")
    # positive control: the compare must flag a mutated string
    assert first_diff("hello", "hellp") is not None
    assert floor64(5134) == 5120
    assert accept_rate({}) == 0.0
    assert accept_rate({"m5_mtp_drafted": 4, "m5_mtp_accepted": 3}) == 0.75
    assert on_grid(4096) and not on_grid(5120)
    # ---- rev 5: PARITY line back to the rev 3 form (testset F3 pattern, verbatim)
    f3 = (r"^Q4M_RADIX_PARITY prompt=[1-9][0-9]* mtp_hit=1 mtp_matched=[1-9][0-9]* mtp_equal=1 ar_hit=1 ar_matched=[1-9][0-9]* "
          r"ar_equal=1 mtp_draft_equal=1 mtp_twin_equal=1 ar_twin_equal=1$")
    pl = evidence_line(5140, True, 4096, True, True, 4096, True)
    assert re.search(f3, evidence_text(pl), re.M) is not None, pl
    assert re.search(f3, evidence_text(pl) + " ar_grid=0", re.M) is None
    assert re.search(f3, pl + " ar_grid=0", re.M) is None
    # positive control: ar_equal=0 must not match
    assert re.search(f3, evidence_text(evidence_line(5140, True, 4096, True, True, 4096, False)), re.M) is None
    # ---- Q4M_RADIX_TURN lines against the testset patterns (F2 l turn 4, F3 conv a/b, s2, r)
    t_cont = (r"^Q4M_RADIX_TURN conv=[ab] turn=[23] k=1 p=[1-9][0-9]* prev_pub=[1-9][0-9]* hit=1 kv_matched=[1-9][0-9]* snap=[1-9][0-9]* "
              r"reuse=[1-9][0-9]* reprefill=[0-9]+ head=exact tail=[01] direct=[01] diverged=[01] pub=[1-9][0-9]* pub_has_end=1 "
              r"drafted=[1-9][0-9]* accepted=[0-9]+ acc_hit=[0-9.]+ acc_cold=[0-9.]+ draft_ok=[01] on_grid=[01] "
              r"twin_equal=(1|-) content_equal=(1|-)$")
    tl = turn_line("a", 2, 1, 6900, 5300, True, 5300, 5300, 5300, 1600, "exact", 0, True, False, 6990, True, 60, 40,
                   0.667, 0.650, True, False, None, None)
    assert tl.startswith("Q4M_RADIX_TURN conv=a turn=2 k=1 p=6900 prev_pub=5300 hit=1 kv_matched=5300 snap=5300 reuse=5300 "
                         "reprefill=1600 head=exact tail=0 direct=1 diverged=0 pub=6990 pub_has_end=1 "), tl
    assert tl.endswith("on_grid=0 twin_equal=- content_equal=-"), tl
    assert re.search(t_cont, "." + evidence_text(tl), re.M) is not None, tl
    # positive control: the glued form, head=absent and pub_has_end=0 must not match
    assert re.search(t_cont, "." + tl, re.M) is None
    assert re.search(t_cont, evidence_text(tl.replace("head=exact", "head=absent")), re.M) is None
    assert re.search(t_cont, evidence_text(tl.replace("pub_has_end=1", "pub_has_end=0")), re.M) is None
    t_s2 = (r"^Q4M_RADIX_TURN conv=s2 turn=1 k=1 p=[1-9][0-9]* prev_pub=0 hit=1 kv_matched=[1-9][0-9]* snap=4096 reuse=[1-9][0-9]* "
            r"reprefill=[0-9]+ head=exact tail=0 direct=0 diverged=0 pub=[1-9][0-9]* pub_has_end=1 drafted=[1-9][0-9]* "
            r"accepted=[0-9]+ acc_hit=[0-9.]+ acc_cold=[0-9.]+ draft_ok=[01] on_grid=1 twin_equal=1 content_equal=1$")
    ts = turn_line("s2", 1, 1, 5300, 0, True, 5200, 4096, 5184, 1204, "exact", 0, False, False, 5400, True, 50, 33,
                   0.660, 0.640, True, True, True, True)
    assert re.search(t_s2, evidence_text(ts), re.M) is not None, ts
    assert re.search(t_s2, evidence_text(ts.replace("snap=4096", "snap=5120")), re.M) is None
    t_r = (r"^Q4M_RADIX_TURN conv=r turn=2 k=1 p=[1-9][0-9]* prev_pub=[1-9][0-9]* hit=1 kv_matched=[1-9][0-9]* snap=[1-9][0-9]* "
           r"reuse=[1-9][0-9]* reprefill=[0-9]+ head=exact tail=[01] direct=1 diverged=0 pub=[1-9][0-9]* pub_has_end=1 "
           r"drafted=[1-9][0-9]* accepted=[0-9]+ acc_hit=[0-9.]+ acc_cold=[0-9.]+ draft_ok=[01] on_grid=[01] "
           r"twin_equal=(1|-) content_equal=(1|-)$")
    pv, kv = 900, 900
    assert direct_flag(pv, kv, 900) and not diverged_flag(pv, kv)
    tr = turn_line("r", 2, 1, 1100, pv, True, kv, 900, 900, 200, "exact", 1, direct_flag(pv, kv, 900), diverged_flag(pv, kv),
                   1010, True, 40, 25, 0.625, 0.600, True, False, None, None)
    assert re.search(t_r, evidence_text(tr), re.M) is not None, tr
    # positive control: a diverged turn is not direct=1
    assert not direct_flag(900, 850, 640) and diverged_flag(900, 850)
    assert re.search(t_r, evidence_text(turn_line("r", 2, 1, 1100, 900, True, 850, 640, 832, 460, "exact", 0, False, True,
                                                  1010, True, 40, 25, 0.625, 0.600, True, False, None, None)), re.M) is None
    t_l = (r"^Q4M_RADIX_TURN conv=l turn=4 k=2 p=(2[0-9]{4}|3[0-9]{4}) prev_pub=[1-9][0-9]* hit=1 kv_matched=[1-9][0-9]* snap=[1-9][0-9]* "
           r"reuse=[1-9][0-9]* reprefill=[0-9]+ head=exact tail=[01] direct=[01] diverged=[01] pub=[1-9][0-9]* pub_has_end=1 "
           r"drafted=[1-9][0-9]* accepted=[0-9]+ acc_hit=[0-9.]+ acc_cold=[0-9.]+ draft_ok=[01] on_grid=[01] "
           r"twin_equal=(1|-) content_equal=(1|-)$")
    tl4 = turn_line("l", 4, 2, 21300, 16000, True, 16000, 16000, 16000, 5300, "exact", 0, True, False, 21400, True, 80, 60,
                    0.750, 0.740, True, False, None, None)
    assert re.search(t_l, evidence_text(tl4), re.M) is not None, tl4
    # positive control: k=1 or a p below 20000 must not match
    assert re.search(t_l, evidence_text(tl4.replace("k=2", "k=1")), re.M) is None
    assert re.search(t_l, evidence_text(tl4.replace("p=21300", "p=9300")), re.M) is None
    # ---- rev 6: pooled accept (testset F3 Q4M_RADIX_ACCEPT pattern, verbatim)
    t_acc = r"^Q4M_RADIX_ACCEPT hit=[0-9]+/[1-9][0-9]* cold=[0-9]+/[1-9][0-9]* margin=[0-9.]+ ok=1$"
    assert pooled_accept(177, 185, 180, 185)[1] is True
    assert pooled_accept(100, 200, 180, 200)[1] is False
    assert pooled_accept(42, 42, 42, 42) == (0.0, True)
    assert pooled_accept(0, 0, 5, 5)[1] is False
    ok_l = accept_line(177, 185, 180, 185, pooled_accept(177, 185, 180, 185)[0], True)
    bad_l = accept_line(100, 200, 180, 200, pooled_accept(100, 200, 180, 200)[0], False)
    assert re.search(t_acc, "." + evidence_text(ok_l), re.M) is not None, ok_l
    assert re.search(t_acc, "." + evidence_text(bad_l), re.M) is None, bad_l
    # draft_ok=0 is informational: the TURN patterns match it
    assert re.search(t_cont, "." + evidence_text(tl.replace("draft_ok=1", "draft_ok=0")), re.M) is not None
    cl = conv_line("a", 3, 2, 2, 1, 0)
    assert cl == "Q4M_RADIX_CONV conv=a turns=3 hits=2 exact=2 direct=1 judged=0", cl
    assert re.search(r"^Q4M_RADIX_CONV conv=a turns=3 hits=2 exact=2 direct=[0-2] judged=[0-2]$", evidence_text(cl), re.M)
    assert re.search(r"^Q4M_RADIX_CONV conv=a turns=3 hits=2 exact=2 direct=[0-2] judged=[0-2]$",
                     evidence_text(conv_line("a", 3, 2, 1, 1, 0)), re.M) is None
    # ---- log parsing and LogTail
    rl = "[q4m_mtp] radix route=hit reason=hit matched=5300 snap_pos=5300 prompt_len=6900 head=exact reuse=5300 tail=1"
    assert parse_route(rl) == {"route": "hit", "reason": "hit", "matched": 5300, "snap_pos": 5300, "prompt_len": 6900,
                               "head": "exact", "reuse": 5300, "tail": 1}
    assert parse_route("[q4m_mtp] radix route=cold reason=miss matched=0 snap_pos=0 prompt_len=9 head=- reuse=0 tail=0")["head"] == "-"
    assert parse_route("[q4m_mtp] radix publish token_len=1 n_blocks=1 snaps=1 prompt_len=1") is None
    pl2 = "[q4m_mtp] radix publish token_len=6990 n_blocks=110 snaps=4096,6900,6990 prompt_len=6900"
    assert parse_publish(pl2) == {"token_len": 6990, "n_blocks": 110, "snaps": [4096, 6900, 6990], "prompt_len": 6900}
    assert parse_publish("[q4m_mtp] radix publish=skip reason=cancel") is None
    # the f3i splice (server.log:1022): a tracing line landed inside the publish line
    sp = ("[q4m_mtp] radix publish token_len=\x1b[2m2026-12-09T18:37:20.663029Z\x1b[0m \x1b[32m INFO\x1b[0m "
          "\x1b[2mlaiath_engine_bridge\x1b[0m\x1b[2m:\x1b[0m  \x1b[3mfields\x1b[0m\x1b[2m=\x1b[0m"
          "\"event=radix_snapshot_captured pos=5270 slot_id=0 src=chunk_end\"")
    assert parse_publish(sp) is None and spliced(sp, "[q4m_mtp] radix publish")
    assert not spliced(pl2, "[q4m_mtp] radix publish") and not spliced(rl, "[q4m_mtp] radix route=")
    assert not spliced("[q4m_mtp] radix publish=skip reason=cancel", "[q4m_mtp] radix publish")
    tmp_root = PYTEST_ROOT / ".laiath" / "tmp" / "run"
    tmp_root.mkdir(parents=True, exist_ok=True)
    lp = tmp_root / f"q4m_radix_logtail_{os.getpid()}.log"
    try:
        lp.write_text("old [q4m_mtp] radix route=cold reason=miss matched=0 snap_pos=0 prompt_len=1 head=-\n", encoding="utf-8")
        lt = LogTail(lp)
        lt.mark()
        assert lt.wait_new("[q4m_mtp] radix route=", timeout=0.3) == [], "a line before the mark must not be returned"
        with open(lp, "a", encoding="utf-8") as fh:
            fh.write(rl + "\nunrelated line\n")
        got = lt.wait_new("[q4m_mtp] radix route=", timeout=2.0)
        assert got == [rl], got
        assert lt.wait_new("[q4m_mtp] radix publish", timeout=0.3) == []
    finally:
        lp.unlink(missing_ok=True)
    # ---- text variants differ in token content from each other and from the plain text
    base = "line one\nline two\nline three\nline four\nline five\nline six"
    vs = {m: text_variant(base, m, "t") for m in ("fwd", "rev", "rot", "eo")}
    assert len(set(vs.values())) == 4, vs
    assert all(sorted(v.split("\n")[1:]) == sorted(base.split("\n")) for v in vs.values())
    assert text_variant(base, "fwd", "a") != text_variant(base, "fwd", "b")
    hdr = (b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + struct.pack("<Q", 12) + b"general.name" + struct.pack("<I", 8)
           + struct.pack("<Q", 3) + b"abc" + struct.pack("<Q", 20) + b"general.architecture" + struct.pack("<I", 8)
           + struct.pack("<Q", 6) + b"qwen35")
    gp = REPO_ROOT / ".laiath" / "tmp" / "run" / "q4m_selftest_arch.gguf"
    gp.parent.mkdir(parents=True, exist_ok=True)
    gp.write_bytes(hdr)
    try:
        assert gguf_arch(gp) == "qwen35", gguf_arch(gp)
    finally:
        gp.unlink(missing_ok=True)
    assert gguf_arch(gp) == ""
    assert model_id_of({"data": [{"id": "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp"}]}) == "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp"
    assert model_id_of({"data": []}) == "" and model_id_of({}) == ""
    assert served_model_id("http://127.0.0.1:9") == ""
    print("SELFTEST OK")
    return 0


# --------------------------------------------------------------------------
# --serve
# --------------------------------------------------------------------------
def serve(args) -> int:
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "server.log"
    argv = build_serve_argv(EXE, args.gguf, args.port, args.max_ctx, enable_admin=args.enable_admin)
    base = f"http://127.0.0.1:{args.port}"
    echo_server_argv(argv)
    senv = server_env(EXE, {**os.environ, "NO_PROXY": "127.0.0.1,localhost"})
    if args.prefill_deterministic:
        senv["LAIATH_PREFILL_ONEDNN_DETERMINISTIC"] = "1"
    if args.mtp_k:
        senv["LAIATH_Q4M_MTP_K"] = str(args.mtp_k)
    print(server_env_line(senv), flush=True)
    t0 = time.time()
    logf = open(log_path, "wb")
    proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, env=senv)
    rc = 1
    try:
        if not wait_ready(base, proc, timeout=1800):
            print(f"server not ready; see {log_path}", flush=True)
            return 2
        echo_phase("ready_server", time.time() - t0)
        env = {**os.environ, "LAIATH_API": base + "/v1", "NO_PROXY": "127.0.0.1,localhost",
               "Q4M_RADIX_SERVER_LOG": str(log_path), "Q4M_RADIX_MTP_K": str(args.mtp_k or 1),
               "LAIATH_MODEL_ARCH": gguf_arch(args.gguf)}
        # conftest `--model` defaults to LAIATH_MODEL or "auto"; the server rejects "auto" (404 model_not_found),
        # so a catalog test that posts `model_name` needs the served id.
        mid = served_model_id(base)
        if mid and not os.environ.get("LAIATH_MODEL"):
            env["LAIATH_MODEL"] = mid
        junit_path = log_dir / "junit.xml"
        junit_path.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "pytest", "-q", "-s", f"--junitxml={junit_path}", *args.pytest]
        rc = subprocess.call(cmd, env=env, cwd=str(PYTEST_ROOT))
        try:
            failures = junit_failures(junit_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            failures = []
        rc = serve_rc(rc, failures)
        if rc == 75:
            print("Q4M_RADIX NOT-JUDGEABLE exit=75", flush=True)
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=60)
        except Exception:
            pass
        logf.close()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for ln in grep_lines(text, "[q4m_mtp] radix "):
        print(ln)
    for prefix in ("[kv_pool] pool_blocks=", "[q4m_mtp] route=", "[q4m_mtp] head_pool "):
        ln = first_line(text, prefix)
        if ln is not None:
            print(ln)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--gguf")
    ap.add_argument("--max-ctx", type=int)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--log-dir", default=str(REPO_ROOT / ".laiath" / "tmp"))
    ap.add_argument("--prefill-deterministic", action="store_true")
    ap.add_argument("--mtp-k", type=int, default=0, help="LAIATH_Q4M_MTP_K for the server (1..4); 0 = unset")
    ap.add_argument("--enable-admin", action="store_true", help="pass --enable-admin to the server (debug dump endpoints)")
    ap.add_argument("--pytest", nargs="+", default=[])
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.serve:
        if not args.gguf or not args.max_ctx or not args.pytest:
            ap.error("--serve needs --gguf, --max-ctx and --pytest <nodeid>...")
        return serve(args)
    ap.error("one of --selftest / --serve is required")
    return 2


if __name__ == "__main__":
    sys.exit(main())
