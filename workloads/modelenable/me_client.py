#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared model-enable client: request bodies, HTTP/SSE helpers, control-marker and n-gram-loop
checks, C-LOGITS index reader, env stripping and a laiath-api server wrapper that tees
GPU-fault lines live."""
from __future__ import annotations

import base64
import fnmatch
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "workloads" / "tests_e2e"))
from server_echo import echo_phase, echo_server_argv, server_env, wait_ready  # noqa: E402

MARKERS = ["<|channel>", "<channel|>", "<|turn>", "<turn|>", "<eos>", "<|im_start|>", "<|im_end|>"]
FAULT_RE = re.compile(
    r"(GPU hang|GPU fault|device lost|DEVICE_LOST|\bTDR\b|UR_RESULT_ERROR|ZE_RESULT_ERROR|page fault|hang detected)", re.I)
TEE_PREFIXES = ("[kv_pool]", "[prefill] effective prefill_chunk_size", "[moe-prefill] minicpm5 grouped m=",
                "[prefill-attn] pf4a", "[prefill-mgrid]",
                "INKLING2-KV-POOL blocks=", "INKLING2-KV-BACKING ",
                "INKLING2-CONV-POOL ", "INKLING2-SLOTS ", "INKLING2-ALLOC ", "INKLING2-DEVICE ",
                # one engine route line and one done line per muse-glimmer request with the drafter loaded
                # (state.rs `MG-SPEC-ROUTE`, `MG-SPEC-DONE`)
                "MG-SPEC-ROUTE ", "MG-SPEC-DONE ",
                # the per-request adaptive-width line (opt-in adaptive verify width)
                "MG-SPEC-ADAPT ")
# the engine FATAL line reaches stdout through the log bridge, behind "<ts> ERROR laiath_engine_bridge: "
TEE_SUBSTRINGS = ("[LAIATH] run_prefill_chunk FATAL",)
MODEL = "default"  # set to the served model id by Server.wait_ready
_REGISTRY = REPO / "laiath" / "crates" / "laiath-diag" / "env-registry.md"
_DEBUG_NAMES = None


def debug_env_names():
    """Names of the registry rows whose class starts with `debug-` (parsed once)."""
    global _DEBUG_NAMES
    if _DEBUG_NAMES is None:
        _DEBUG_NAMES = set()
        try:
            text = _REGISTRY.read_text(encoding="utf-8")
        except OSError:
            text = ""
        for line in text.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if line.lstrip().startswith("|") and len(cells) >= 2 and cells[1].startswith("debug-"):
                _DEBUG_NAMES.add(cells[0])
    return _DEBUG_NAMES


def control_markers(text, extra=()):
    """Marker strings of the union set found in `text`."""
    return [m for m in list(MARKERS) + list(extra) if m and m in (text or "")]


def manifest_markers(manifest):
    """Control-marker strings of a model manifest (the think pair is not among them)."""
    return list(manifest["control_markers"])


def scan_markers(text, markers):
    """The markers found in `text`."""
    return [m for m in markers if m and m in (text or "")]


def ngram_loop(text, n=8, repeats=4):
    """True when a run of the same `n` whitespace words repeats `repeats` times back to back."""
    w = (text or "").split()
    span = n * (repeats - 1)
    return any(all(w[i + j] == w[i + j + n] for j in range(span)) for i in range(len(w) - n * repeats + 1))


def degeneracy_reason(text, markers):
    """First reason `text` is degenerate (a marker, then a loop), else None."""
    hit = scan_markers(text, markers)
    if hit:
        return f"leaked control token {hit[0]!r}"
    if ngram_loop(text):
        return "8-word n-gram repeated 4 or more times"
    return None


def read_logits_index(dir_):
    """Yield the C-LOGITS `logits.jsonl` lines of `dir_` in write order (nothing when the file is absent)."""
    p = Path(dir_) / "logits.jsonl"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def chat_body(messages, *, request_id=None, enable_thinking=None, **kw):
    """OpenAI chat body. `enable_thinking=None` omits the key (template default).
    `request_id` goes to execution_plan.lineage.request_id (handler.rs:172 reads
    lineage only inside execution_plan)."""
    body = {"model": kw.pop("model", MODEL), "messages": messages}
    body.update(kw)
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if request_id:
        body["execution_plan"] = {"lineage": {"request_id": str(request_id)}}
    return body


def data_url(png_path):
    """`data:image/png;base64,...` URL of a local PNG (handler.rs:204 resolves image urls before translation)."""
    return "data:image/png;base64," + base64.b64encode(Path(png_path).read_bytes()).decode("ascii")


def image_message(png_path, text, role="user"):
    """OpenAI chat message with a text part and one `image_url` part built from a local PNG."""
    return {"role": role, "content": [{"type": "text", "text": text},
                                      {"type": "image_url", "image_url": {"url": data_url(png_path)}}]}


def read_fixture_table(fixtures_dir, manifest=None):
    """Image fixtures: `[{name, path, prompt, expect_regex}]`. Rows come from `<fixtures_dir>/fixtures.json` (WP5
    make_fixtures.py: `{name, prompt, expect_regex}`, PNG at `<fixtures_dir>/<name>.png`); a row without a prompt or
    regex takes it from the manifest `vision.prompts` entry of the same name. The driver holds no answers itself."""
    fdir = Path(fixtures_dir)
    rows = json.loads((fdir / "fixtures.json").read_text(encoding="utf-8"))
    rows = rows.get("fixtures", rows) if isinstance(rows, dict) else rows
    by_name = {p["name"]: p for p in ((manifest or {}).get("vision") or {}).get("prompts", [])}
    out = []
    for r in rows:
        merged = dict(by_name.get(r["name"], {}))
        merged.update({k: v for k, v in r.items() if v})
        merged["path"] = str(fdir / f"{r['name']}.png")
        out.append(merged)
    return out


def read_geometry_table(fixtures_dir):
    """`geometry.json` rows (`{name, w, h, n_merged}`) with their PNG path; empty when the file is absent."""
    g = Path(fixtures_dir) / "geometry.json"
    if not g.exists():
        return []
    rows = json.loads(g.read_text(encoding="utf-8"))
    rows = rows.get("images", rows) if isinstance(rows, dict) else rows
    return [dict(r, path=str(Path(fixtures_dir) / f"{r['name']}.png")) for r in rows]


def strip_env(env, allow=()):
    """Copy of env without any LAIATH_* name outside `allow`."""
    allow = set(allow) | {"LAIATH_INKLING2_TAP_DUMP"}
    return {k: v for k, v in env.items() if not k.startswith("LAIATH_") or k in allow}


def extra_argv_from_env(environ=None):
    """C-ARGV: LAIATH_ME_EXTRA_ARGV, shlex-split (empty when unset)."""
    return shlex.split((os.environ if environ is None else environ).get("LAIATH_ME_EXTRA_ARGV", ""))


def drop_flag_pair(argv, flag):
    """Copy of argv without `flag <value>` / `flag=<value>` (C-BGLOAD: the case's value in LAIATH_ME_EXTRA_ARGV wins)."""
    out, skip = [], False
    for a in (str(x) for x in argv):
        if skip:
            skip = False
        elif a == flag:
            skip = True
        elif not a.startswith(flag + "="):
            out.append(a)
    return out


ONEAPI_BINS = ("compiler", "dnnl", "mkl", "tbb", "ocloc", "umf", "tcm", "ipp", "ippcp")


def runtime_path(env):
    """On Windows, env with System32 and the oneAPI runtime `bin` dirs ($LAIATH_ONEAPI, default
    C:/Program Files (x86)/Intel/oneAPI) put on PATH, as start-laiath-api does; elsewhere env unchanged.
    Without them laiath-api.exe exits 0xC0000135 (DLL not found) before writing a log line.
    SystemRoot is also carried: without it Winsock init fails and the listener bind returns
    os error 10106 (WSAEPROVIDERFAILEDINIT) after the engine is ready."""
    if os.name != "nt":
        return env
    root = Path(os.environ.get("LAIATH_ONEAPI", "C:/Program Files (x86)/Intel/oneAPI"))
    sysroot = os.environ.get("SystemRoot", r"C:\Windows")
    if not any(k.upper() == "SYSTEMROOT" for k in env):
        env = dict(env, SystemRoot=sysroot)
    dirs = [str(root / c / "latest" / "bin") for c in ONEAPI_BINS if (root / c / "latest" / "bin").is_dir()]
    dirs += [os.path.join(sysroot, "System32"), sysroot]
    have = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    low = {os.path.normcase(os.path.normpath(p)) for p in have}
    add = [d for d in dirs if os.path.normcase(os.path.normpath(d)) not in low]
    return dict(env, PATH=os.pathsep.join(add + have))


def laiath_names(env):
    return sorted(k for k in env if k.startswith("LAIATH_"))


# a server configuration rejects urllib's default agent with 403
_HEADERS = {"Content-Type": "application/json", "User-Agent": "curl/8.0"}


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url, body=None):
    """(status, parsed json or text). No client timeout: a long prefill is legitimate."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=_HEADERS)
    try:
        with _opener().open(req) as r:
            raw = r.read().decode("utf-8", "replace")
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read().decode("utf-8", "replace"), e.code
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw


def http_sse(url, body):
    """(status, [chunk dicts]) for a streaming POST; the [DONE] sentinel is dropped."""
    body = dict(body, stream=True)
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=_HEADERS)
    chunks = []
    with _opener().open(req) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    chunks.append(json.loads(payload))
        return r.status, chunks


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _real(path):
    return os.path.realpath(path).replace("\\", "/")


def build_line(maps_text, exe, side, pid):
    """SC-BUILD line from /proc/<pid>/maps text: which laiath libraries the served process mapped.
    Returns (line, ok); ok iff engine and kernels libs are mapped from the exe's own tree and no mc kernels dll is."""
    paths, mc = [], 0
    for ln in maps_text.splitlines():
        parts = ln.split(None, 5)
        if len(parts) < 6 or not parts[5].startswith("/"):
            continue
        path = parts[5]
        if path.endswith(" (deleted)"):
            path = path[:-len(" (deleted)")]
        if os.path.basename(path) == "liblaiath_mc_kernels.so":
            mc += 1
        if path not in paths:
            paths.append(path)
    engine = next((x for x in paths if fnmatch.fnmatch(os.path.basename(x), "liblaiath_engine*.so")), None)
    kernels = next((x for x in paths if os.path.basename(x) == "liblaiath_kernels.so"), None)
    root = _real(os.path.dirname(str(exe))) + "/"
    outside = sum(1 for x in paths if fnmatch.fnmatch(os.path.basename(x), "liblaiath*.so")
                  and not (_real(x) + "/").startswith(root))
    ok = engine is not None and kernels is not None and outside == 0 and mc == 0
    if ok:
        verdict = "ok"
    else:
        why = []
        if engine is None:
            why.append("no-engine-so")
        if kernels is None:
            why.append("no-kernels-so")
        if outside:
            why.append("libs-outside")
        if mc:
            why.append("mc-dll-mapped")
        verdict = "FAIL:" + ",".join(why)
    line = (f"SC-BUILD side={side} pid={pid} exe={exe} engine_so={engine or 'none'} kernels_so={kernels or 'none'} "
            f"libs_outside={outside} mc_dll_mapped={mc} verdict={verdict}")
    return line, ok


def print_build_line(srv, side):
    """Print the SC-BUILD line of the server process srv.proc (reads /proc/<pid>/maps); True iff ok."""
    pid = srv.proc.pid
    try:
        with open(f"/proc/{pid}/maps", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        print(f"SC-BUILD side={side} pid={pid} exe={srv.exe} engine_so=none kernels_so=none libs_outside=0 "
              f"mc_dll_mapped=0 verdict=FAIL:no-maps", flush=True)
        return False
    line, ok = build_line(text, srv.exe, side, pid)
    print(line, flush=True)
    return ok


class Server:
    """laiath-api child. Output is teed live: GPU-fault lines go to
    stdout as the server writes them; every line goes to <out>/server.log and self.lines."""

    def __init__(self, exe, gguf, extra_argv, env, out_dir, phase="server-ready"):
        self.phase = phase
        self.exe, self.port = str(exe), free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env_argv = extra_argv_from_env()
        extra_argv = [str(a) for a in extra_argv]
        if "--max-concurrent" in env_argv or any(a.startswith("--max-concurrent=") for a in env_argv):
            extra_argv = drop_flag_pair(extra_argv, "--max-concurrent")
        self.argv = [self.exe, "--gguf", str(gguf), "--port", str(self.port)] + extra_argv + env_argv
        self._bg_stop, self._bg_threads, self._bg_done = threading.Event(), [], [0]
        self.env = server_env(exe, runtime_path(env))
        self.lines, self.proc = [], None
        self.log_path = Path(out_dir) / "server.log"
        self._lock = threading.Lock()

    def start(self):
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        echo_server_argv(self.argv)
        self.t0 = time.time()
        self.proc = subprocess.Popen(self.argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self.env,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1)
        self._th = threading.Thread(target=self._pump, daemon=True)
        self._th.start()

    def _pump(self):
        with open(self.log_path, "w", encoding="utf-8") as f:
            for line in self.proc.stdout:  # ends when the child closes its pipe (exit)
                line = line.rstrip("\r\n")
                f.write(line + "\n")
                f.flush()
                with self._lock:
                    # receipt time (time.monotonic, the perf driver's one clock), parallel to lines; created lazily
                    # so a Server built with __new__ in a test that sets only lines/_lock still pumps
                    if not hasattr(self, "line_times"):
                        self.line_times = [None] * len(self.lines)
                    self.lines.append(line)
                    self.line_times.append(time.monotonic())
                if (FAULT_RE.search(line) or line.startswith(TEE_PREFIXES)
                        or any(s in line for s in TEE_SUBSTRINGS)):  # C-KVLINE: engine line copied unchanged
                    print(line, flush=True)

    def snapshot(self):
        with self._lock:
            return list(self.lines)

    def snapshot_timed(self):
        """[(line, receipt time)] parallel to snapshot(); the time is time.monotonic() at receipt."""
        with self._lock:
            times = getattr(self, "line_times", [])
            return [(l, times[i] if i < len(times) else None) for i, l in enumerate(self.lines)]

    def wait_ready(self):
        """True once /ready answers; then MODEL is the id of /v1/models (the server rejects any other name)."""
        global MODEL
        ok = wait_ready(self.base, self.proc)
        if not ok and self.proc is not None and self.proc.poll() is not None:
            self._th.join(timeout=5)  # let the pump drain the child's last lines
            print(f"SERVER_EXIT code={self.proc.returncode}", flush=True)
            lines = self.snapshot()
            # the last line naming the failure first: a trailing unrelated line must not hide an engine_init error
            cause = next((l for l in reversed(lines) if "Error:" in l or "engine_init" in l), None)
            if cause is not None:
                print(f"SERVER_CAUSE {cause}", flush=True)
            for line in lines[-30:]:
                print(f"SERVER_TAIL {line}", flush=True)
        if ok:
            echo_phase(self.phase, time.time() - self.t0)
            try:
                self._check_diagnostics()
            except RuntimeError:
                self.stop()  # the caller never gets the Server back: do not orphan a loaded engine holding GPU memory
                raise
            status, models = http_json(self.base + "/v1/models")
            if status == 200 and isinstance(models, dict) and models.get("data"):
                MODEL = models["data"][0]["id"]
            self._start_bg_load()
        return ok

    def _start_bg_load(self):
        """C-BGLOAD: LAIATH_ME_BG_LOAD=N starts N greedy streaming fillers (64 tokens a request, looping until stop())."""
        try:
            n = int(os.environ.get("LAIATH_ME_BG_LOAD", "0") or 0)  # strip_env hides LAIATH_* from the child only
        except ValueError:
            n = 0
        self._bg_n = n
        for i in range(n):
            t = threading.Thread(target=self._bg_filler, args=(i,), daemon=True)
            t.start()
            self._bg_threads.append(t)

    def _bg_filler(self, i):
        body = chat_body([{"role": "user", "content": f"Filler {i}: write a short story about a lighthouse keeper."}],
                         enable_thinking=False, temperature=0, max_tokens=64)
        while not self._bg_stop.is_set():  # each request is finite (64 tokens); stop() sets the event
            try:
                http_sse(self.base + "/v1/chat/completions", body)
                self._bg_done[0] += 1
            except Exception:  # noqa: BLE001 - background load never fails the case; `done` shows what ran
                time.sleep(0.5)

    def _check_diagnostics(self):
        """Fail fast when debug-class variables are set but the server lacks the diagnostics feature."""
        names = sorted(n for n in (getattr(self, "env", None) or {}) if n in debug_env_names())
        if not names:
            return
        status, ver = http_json(self.base + "/version")
        if status == 200 and isinstance(ver, dict) and ver.get("diagnostics") is False:
            vals = {k: ("absent" if k not in ver else json.dumps(ver[k]))
                    for k in ("diagnostics_api", "diagnostics_engine")}
            hints = []
            if ver.get("diagnostics_api") is False:
                hints.append("Rebuild laiath-api with --features ...,diagnostics")
            if ver.get("diagnostics_engine") is False:
                hints.append("Rebuild laiath-engine with --features ...,diagnostics")
            elif "diagnostics_engine" in ver and ver["diagnostics_engine"] is None:
                hints.append("the engine did not report its build state")
            if not hints:
                hints.append("Rebuild laiath-engine and laiath-api with --features ...,diagnostics")
            raise RuntimeError(
                "server built without the diagnostics feature; %s are ignored (diagnostics_api=%s, "
                "diagnostics_engine=%s). %s" % (", ".join(names), vals["diagnostics_api"],
                                                vals["diagnostics_engine"], "; ".join(hints)))

    def exit_code(self):
        return self.proc.poll()

    def stop(self):
        if getattr(self, "_bg_threads", None):
            self._bg_stop.set()
            for t in self._bg_threads:
                t.join(timeout=120)
            print(f"ME_BGLOAD n={self._bg_n} done={self._bg_done[0]}", flush=True)
            self._bg_threads = []
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait()
        self._th.join()
        return self.proc.returncode


def selector_index(selector):
    """k of an ONEAPI_DEVICE_SELECTOR of the exact form `level_zero:<k>`, else None (any other form: no guess)."""
    m = re.fullmatch(r"\s*level_zero:(\d+)\s*", selector or "")
    return int(m.group(1)) if m else None


def masked_mem_line(lines, selector=None):
    """The MEM line of the one card gpu_free_mem.py --hw output names: the only MEM line, else (ZE_AFFINITY_MASK: the
    Sysman walk lists every card, the core walk only the masked one) the MEM line of the Sysman index whose
    `HW <i> uuid` equals the single core `HW - drv<d>.gpu<k>` uuid. Several core uuids: ONEAPI_DEVICE_SELECTOR
    `level_zero:<k>` (selector, default the env value; the core walk does not apply it) names core gpu<k>, used only
    when the core walk is one driver with gpu0..gpu<n-1> and no HW-ERR core line. None when unmatched or ambiguous."""
    lines = [l.strip() for l in lines]
    mem = [l for l in lines if l.startswith("MEM ")]
    walk = [m.groups() for m in (re.match(r"HW - drv(\d+)\.gpu(\d+) (\S+)$", l) for l in lines) if m]
    core = {u for _, _, u in walk}
    if len(mem) == 1 and not core:
        return mem[0]
    if len(core) > 1:
        k = selector_index(os.environ.get("ONEAPI_DEVICE_SELECTOR") if selector is None else selector)
        clean = (not any(l.startswith("HW-ERR - drv") for l in lines) and {d for d, _, _ in walk} == {"0"}
                 and [int(g) for _, g, _ in walk] == list(range(len(walk))))
        if k is None or not clean or k >= len(walk):
            return None
        core = {walk[k][2]}
    if len(core) != 1:
        return None
    uuid = next(iter(core))
    idx = [m.group(1) for m in (re.match(r"HW (\d+) uuid (\S+)$", l) for l in lines) if m and m.group(2) == uuid]
    if len(idx) != 1:
        return None
    hit = [l for l in mem if l.split()[1:2] == [idx[0]]]
    return hit[0] if len(hit) == 1 else None


def selected_mem_line(returncode, stdout):
    """masked_mem_line of a `gpu_free_mem.py --hw` run, with the exit status and MEM-ERR lines judged for the selected
    card only (a MEM-ERR on another card sets exit 1 but is not this card's failure). Two rules: a script-level
    `MEM-ERR -` line (no card index) is a failed read, returns None; `others_err` counts only MEM-ERR lines with a
    numeric index different from the selected one, so `-` never counts as another card."""
    lines = stdout.splitlines()
    line = masked_mem_line(lines)
    if line is None:
        return None
    if any(l.startswith("MEM-ERR") and l.split()[1:2] == ["-"] for l in lines):
        return None
    idx = line.split()[1]
    if any(l.startswith("MEM-ERR") and l.split()[1:2] == [idx] for l in lines):
        return None
    others_err = any(l.startswith("MEM-ERR") and l.split()[1:2] != [idx]
                     and all(t.isdigit() for t in l.split()[1:2]) and len(l.split()) > 1 for l in lines)
    if returncode != 0 and not others_err:
        return None
    return line


def gpu_free_bytes():
    """`free` bytes of the one device .laiath/scripts/gpu_free_mem.py reports (under a ZE_AFFINITY_MASK, the masked
    card, selected by uuid), else None (a failed read of that card, zero or ambiguous MEM lines, never a guessed index)."""
    try:
        p = subprocess.run([sys.executable, str(REPO / ".laiath" / "scripts" / "gpu_free_mem.py"), "--hw"],
                           capture_output=True, text=True)
    except OSError:
        return None
    line = selected_mem_line(p.returncode, p.stdout)
    if line is None:
        return None
    m = re.search(r"\bfree=(\d+)", line)
    return int(m.group(1)) if m else None


def peak_vram_reading(base, free_before, free_after, cap, floor):
    """(PERF_PEAK_VRAM line, vacuous) from one scrape of <base>/v1/metrics (untagged gauges only)."""
    status, body = http_json(base + "/v1/metrics")
    text = body if isinstance(body, str) else ""
    vals = {}
    if status == 200:
        for key, pat in (("bytes", r"^laiath_peak_vram_bytes (\d+)"), ("host", r"^laiath_peak_host_pinned_bytes (\d+)")):
            for l in text.splitlines():
                m = re.match(pat, l)
                if m:
                    vals[key] = int(m.group(1))
                    break
    b, h = vals.get("bytes"), vals.get("host")
    dev = max(0, free_before - free_after) if free_before is not None and free_after is not None else None
    if b is None or h is None or dev is None:
        vacuous, fit = True, False
    else:
        vacuous = b + h < floor
        fit = False if vacuous else max(b + h, dev) <= cap
    f = lambda v: "missing" if v is None else str(v)
    line = (f"PERF_PEAK_VRAM bytes={f(b)} host_pinned={f(h)} dev_delta={f(dev)} floor={floor} cap={cap} "
            f"fit={str(fit).lower()}")
    return line, vacuous


def fault_lines(lines):
    return [l for l in lines if FAULT_RE.search(l)]
