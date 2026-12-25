#!/usr/bin/env python3
"""V14 restore-tier bench: TTFT of the same 8K prefix after host restore vs SSD restore vs cold.

Phases (3 reps each): host (tier on, demote -> HostResident, replay confirmed by kv_host_restore_ok),
ssd (restart with LAIATH_KV_HOST_TIER_BYTES=0, demote -> OnDisk, replay confirmed by kv_restore_ok),
cold (distinct 8K prefixes).  --selftest runs the whole flow against an in-process stub server.
"""
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PROMPTS = os.path.join(REPO, "workloads", "perf-sweep", "prompts.json")
ARGV = ["--no-mtp", "--max-concurrent", "1", "--max-ctx", "10240", "--pool-blocks", "400",
        "--kv-cache-dtype", "bf16", "--nvme-offload-dir", "*"]
HOST_ENV = {"LAIATH_KV_HOST_TIER_BYTES": "1073741824",
            "RUST_LOG": "info,laiath_cache::radix=debug,laiath_engine=debug"}
REPS = 3
HOST_EV = re.compile(r"kv_host_restore_ok")
SSD_EV = re.compile(r"kv_restore_ok")


def http(url, body=None, timeout=1800):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def launch_real(env_over, tag):
    """Start laiath-api with the V14 argv; returns (base_url, log_path, stop)."""
    binp = os.environ.get("LAIATH_API_BIN", os.path.join(REPO, "laiath", "target", "release", "laiath-api"))
    gguf = os.path.join(os.environ.get("LAIATH_MODEL_DIR", "/models"), "Qwen3.8-27B-GGUF", "Qwen3.8-27B-Q4_K_M.gguf")
    work = tempfile.mkdtemp(prefix=f"restore_bench_{tag}_")
    offload = os.path.join(work, "offload")
    os.makedirs(offload)
    argv = [offload if a == "*" else a for a in ARGV]
    port = free_port()
    log = os.path.join(work, "server.log")
    print(f"SERVER_ARGV {' '.join(argv)} env={json.dumps(env_over)} phase={tag}", flush=True)
    env = dict(os.environ, **env_over)
    # laiath-api has no rpath: the kernels/engine .so sit next to it (server_env contract).
    ld = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = os.path.dirname(binp) + (":" + ld if ld else "")
    lf = open(log, "w")
    proc = subprocess.Popen([binp, "--gguf", gguf, "--host", "127.0.0.1", "--port", str(port)] + argv,
                            stdout=lf, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"

    def stop():
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        lf.close()
        shutil.rmtree(offload, ignore_errors=True)

    for _ in range(600):
        if proc.poll() is not None:
            raise SystemExit(f"server died; see {log}")
        try:
            http(base + "/health", timeout=5)
            break
        except Exception:
            time.sleep(2)
    else:
        stop()
        raise SystemExit("server health timeout")
    return base, log, stop


def count_events(log, rx):
    with open(log, errors="replace") as f:
        return sum(1 for line in f if rx.search(line))


def wait_events(log, rx, want, secs=10):
    end = time.time() + secs
    n = count_events(log, rx)
    while n < want and time.time() < end:
        time.sleep(0.25)
        n = count_events(log, rx)
    return n


def chat(base, model, content, handle=None):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 8,
            "temperature": 0.0, "stream": False, "thinking": False}
    if handle:
        body["extras"] = {"engine.cache_session": handle}
    t0 = time.time()
    d = http(base + "/v1/chat/completions", body)
    wall = (time.time() - t0) * 1000.0
    m = d.get("laiath_metrics", {}) or {}
    ttft = m.get("server_ttft_ms")
    return float(ttft) if ttft is not None else wall


def reps(base, model, log, prompt, rx, demote_each):
    """turn 1 (session), then REPS x (demote, replay); returns (ttfts, confirmed event count)."""
    handle = http(base + "/v1/admin/cache/open_session", {"priority": 0})["handle"]
    chat(base, model, prompt, handle)
    base_n = count_events(log, rx)
    ttfts = []
    for i in range(REPS):
        out = http(base + "/v1/admin/cache/demote", {"handle": handle}) if demote_each else {}
        print(f"DEMOTE rep={i + 1} outcome={out.get('outcome')}", flush=True)
        ttfts.append(chat(base, model, prompt, handle))
        wait_events(log, rx, base_n + i + 1)
    return ttfts, count_events(log, rx) - base_n


def run_bench(launch):
    prompt8k = json.load(open(PROMPTS, encoding="utf-8"))["8K"]["content"] if os.path.exists(PROMPTS) else "x " * 100
    run = uuid.uuid4().hex[:8]

    def uniq(tag):
        return f"// restore-bench {run} {tag}\n" + prompt8k

    base, log, stop = launch(HOST_ENV, "host")
    try:
        model = http(base + "/v1/models")["data"][0]["id"]
        host_ttft, host_ev = reps(base, model, log, uniq("host"), HOST_EV, True)
        with open(log, errors="replace") as f:
            for line in f:
                if "[kv_host_tier]" in line or "[kv_pool]" in line:
                    print(line[line.index("[kv_"):].rstrip(), flush=True)
    finally:
        stop()

    base, log, stop = launch(dict(HOST_ENV, LAIATH_KV_HOST_TIER_BYTES="0"), "ssd")
    try:
        model = http(base + "/v1/models")["data"][0]["id"]
        ssd_ttft, ssd_ev = reps(base, model, log, uniq("ssd"), SSD_EV, True)
        cold_ttft = [chat(base, model, uniq(f"cold{i}-{uuid.uuid4().hex}")) for i in range(REPS)]
    finally:
        stop()

    h, s, c = (statistics.median(x) for x in (host_ttft, ssd_ttft, cold_ttft))
    print(f"BENCH_RESULT host_events={host_ev} ssd_events={ssd_ev} host_ttft={host_ttft} ssd_ttft={ssd_ttft} "
          f"cold_ttft={cold_ttft}", flush=True)
    print(f"PERF_RATIO host_restore_ttft_ms={h:.4f} base={s:.4f} ratio={h / s:.4f}")
    print(f"PERF_RATIO ssd_restore_ttft_ms={s:.4f} base={c:.4f} ratio={s / c:.4f}")
    ok = host_ev == REPS and ssd_ev == REPS and h < s < c
    if h < s < c:
        print("RESTORE_ORDER host<ssd<cold")
    return 0 if ok else 1


# ---------------------------------------------------------------- selftest stub
class Stub:
    def __init__(self, host_bytes, logpath):
        self.host_bytes, self.log, self.tier = host_bytes, logpath, {}
        self.seen = set()
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                b = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self._send({"data": [{"id": "stub-model"}]} if self.path.endswith("/models") else {"ok": 1})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
                if self.path.endswith("/open_session"):
                    return self._send({"outcome": "opened", "handle": "42"})
                if self.path.endswith("/demote"):
                    stub.tier["42"] = "host" if stub.host_bytes else "disk"
                    return self._send({"outcome": "demoted"})
                key = body["messages"][0]["content"]
                h = (body.get("extras") or {}).get("engine.cache_session")
                t = stub.tier.pop(h, None) if h else None
                ttft = 100.0
                if t == "host":
                    ttft = 20.0
                    stub.emit("kv_host_restore_ok path_tag=1 bytes=1 n_blocks=1")
                elif t == "disk":
                    ttft = 50.0
                    stub.emit("[laiath/offload] kv_restore_ok disk_id=1 n_blocks=1 mtp_filled=0")
                self._send({"laiath_metrics": {"server_ttft_ms": ttft}})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def emit(self, line):
        with open(self.log, "a") as f:
            f.write(line + "\n")


def selftest():
    d = tempfile.mkdtemp()
    n = [0]

    def make_launch(broken=None):
        def launch(env, tag):
            n[0] += 1
            lp = os.path.join(d, f"s{n[0]}.log")
            open(lp, "w").write("[kv_host_tier] enabled=true reason=ok budget_bytes=1073741824\n"
                                if tag == "host" else "")
            hb = int(env["LAIATH_KV_HOST_TIER_BYTES"])
            if broken == "nohost":
                hb = 0
            st = Stub(hb, lp)
            return f"http://127.0.0.1:{st.srv.server_address[1]}", lp, st.srv.shutdown
        return launch

    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_bench(make_launch())
    out = buf.getvalue()
    assert rc == 0, out
    assert "BENCH_RESULT host_events=3 ssd_events=3 " in out, out
    assert "RESTORE_ORDER host<ssd<cold" in out, out
    assert re.search(r"PERF_RATIO host_restore_ttft_ms=20\.0000 base=50\.0000 ratio=0\.4000", out), out
    assert re.search(r"PERF_RATIO ssd_restore_ttft_ms=50\.0000 base=100\.0000 ratio=0\.5000", out), out
    # negative: host phase silently lands on SSD -> no kv_host_restore_ok, must fail, no RESTORE_ORDER claim of events
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_bench(make_launch("nohost"))
    assert rc == 1 and "host_events=0" in buf.getvalue(), buf.getvalue()
    print("BENCH SELFTEST PASS")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    sys.exit(run_bench(launch_real))
