#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Vision x concurrency leg on the merged S4 batched path (plan.md C-VCONC, WP-V3 -> T03).

Four requests against one `--mmproj` server: two long-essay text decoders, an img256 describe and an img1024 describe
behind a 5800-6200 token document filler (its image lands in a later prefill chunk, interleaved with decode). Each reply
is compared with its sequential solo twin (me_concurrent_eq pair_verdicts, tie rule only for the chunked image row).

Lines: `ME_CONC mode=vision ...` (conc_line), `<TAG> VCONC img_chunks= interleaved= span_chunks= img_span_chunk_interleaved=`,
`<TAG> ESSAY completion_tokens=<a>,<b>`, `<TAG> DEVMEM dev= devices= samples= min_free= size= ok=` and `<TAG> PASS` or
`<TAG> FAIL <terms>`. The verdict constants are DA rows of design-alignment.md.
me_concurrent_eq.py is a shared S4 driver: imported, never edited (its run_request drops usage.completion_tokens, which
the ESSAY diagnostic needs, so the request loop here is a local twin of run_solo / run_concurrent)."""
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

HERE = Path(__file__).resolve().parent
ME = HERE.parent
REPO = ME.parents[1]
sys.path.insert(0, str(ME))
import me_client  # noqa: E402
import me_concurrent_eq as ce  # noqa: E402

GPU_FREE_MEM = REPO / ".laiath" / "scripts" / "gpu_free_mem.py"
IMAGE_ID = 200054  # <|content_image|> expansion id (C-IDS)
IMG1024_IDS = 256  # n_merged of the 640x640 fixture
MIN_VCONC_BATCH = 3  # 2 text rows + at least one image row in a batch
MIN_FREE_BYTES = 2147483648  # 2 GiB above the largest single tracked step of S4 T08 (plan.md RA-13)
MIN_SAMPLES = 3
ESSAY_TOKENS = 600
# Rate basis for the essay length: 600 tokens at the S3 AR decode median 46.52 tok/s (s3-perf runs/V21-20261218T181506Z.log)
# is about 12.9 s of decode per text session; img1024 joins at about 1.0 s + ViT + 6250 / 2205 tok/s (S3 prefill_8k) =
# about 4.3 s and img256 under 1 s, a margin of about 3x: both image sessions join while the text sessions still decode.
ESSAYS = ("Write a long essay of at least 600 words on the history of lighthouses.",
          "Write a long essay of at least 600 words on how bread is baked and why it rises.")
FILLER_RANGE = (5800, 6200)


class DriverError(ce.DriverError):
    pass


# ---------------------------------------------------------------- pure helpers

def load_fixtures(dir_, manifest=None):
    """{name: row} of me_client.read_fixture_table (rows hold prompt, expect_regex, path)."""
    return {r["name"]: r for r in me_client.read_fixture_table(dir_, manifest)}


def build_specs(fx, filler, extras=None):
    """The four leg specs in order: essay, essay, img256, img1024 (RT-56: every request carries `extras`)."""
    ex = extras if extras is not None else ce.DISABLE_RADIX
    return [
        ce.spec_of(ce.user(ESSAYS[0]), max_tokens=ESSAY_TOKENS, extras=ex),
        ce.spec_of(ce.user(ESSAYS[1]), max_tokens=ESSAY_TOKENS, extras=ex),
        ce.spec_of([me_client.image_message(fx["img256"]["path"], fx["img256"]["prompt"])], max_tokens=64, delay=0.5, extras=ex),
        ce.spec_of(img1024_messages(fx, filler), max_tokens=64, delay=1.0, extras=ex),
    ]


def img1024_messages(fx, filler):
    return [me_client.image_message(fx["img1024"]["path"], "Document:\n" + filler + "\n\n" + fx["img1024"]["prompt"])]


def server_env_extra(mmproj):
    """The LAIATH_ME_EXTRA_ARGV value that adds --mmproj (Run.start builds none, me_concurrent_eq.py:382-399)."""
    return f"--mmproj {mmproj}"


# device choice and memory (RT-62, RT-63) --------------------------------------

def choose_device(hw_text, device=0):
    """(dev, devices): the sysman index whose `HW <i> uuid <hex>` equals the core uuid of `HW - drv0.gpu<device> <hex>`;
    dev -1 when the core uuid or the sysman match is missing or not unique. devices = number of `MEM <i>` lines."""
    lines = [l.strip() for l in hw_text.splitlines()]
    devices = sum(1 for l in lines if l.startswith("MEM ") and l.split()[1:2] and l.split()[1].isdigit())
    core = [m.group(1) for m in (re.match(rf"HW - drv0\.gpu{int(device)} (\S+)$", l) for l in lines) if m]
    if len(core) != 1:
        return -1, devices
    idx = [m.group(1) for m in (re.match(r"HW (\d+) uuid (\S+)$", l) for l in lines) if m and m.group(2) == core[0]]
    if len(idx) != 1:
        return -1, devices
    return int(idx[0]), devices


def mem_of(text, dev):
    """(free, size) of the `MEM <dev> loc= free= size=` line of a gpu_free_mem.py run, else None."""
    for l in text.splitlines():
        t = l.split()
        if len(t) >= 2 and t[0] == "MEM" and t[1] == str(dev):
            f = re.search(r"\bfree=(\d+)", l)
            s = re.search(r"\bsize=(\d+)", l)
            if f:
                return int(f.group(1)), int(s.group(1)) if s else 0
    return None


def devmem_verdict(dev, devices, frees, size):
    """(ok, DEVMEM line suffix) after `<TAG> DEVMEM `: dev >= 0, samples >= MIN_SAMPLES, min_free >= MIN_FREE_BYTES."""
    mn = min(frees, default=0)
    ok = dev >= 0 and len(frees) >= MIN_SAMPLES and mn >= MIN_FREE_BYTES
    return ok, f"dev={dev} devices={devices} samples={len(frees)} min_free={mn} size={size} ok={int(ok)}"


def run_gpu_free_mem(args, env, timeout=120):
    try:
        p = subprocess.run([sys.executable, str(GPU_FREE_MEM)] + list(args), capture_output=True, text=True, env=env,
                           timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return p.stdout


class Sampler(threading.Thread):
    """gpu_free_mem.py back to back (no sleep) until stop(); keeps the served device's `free` readings."""

    def __init__(self, dev, env):
        super().__init__(daemon=True)
        self.dev, self.env, self.frees, self.size, self._stop_ev = dev, env, [], 0, threading.Event()

    def run(self):
        while not self._stop_ev.is_set():
            got = mem_of(run_gpu_free_mem([], self.env), self.dev)
            if got:
                self.frees.append(got[0])
                self.size = got[1] or self.size

    def stop(self):
        self._stop_ev.set()
        self.join(timeout=120)


# image span and chunks (RT-67) -------------------------------------------------

def read_ids_rows(path):
    """The `{"i","n","ids"}` rows of the LAIATH_DUMP_PROMPT_IDS file, in write order (empty when the file is absent)."""
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def image_span(rows, after):
    """[first, last + 1) of id IMAGE_ID in the last row written after the first `after` rows (the concurrent phase)
    that holds IMG1024_IDS such ids; the solo row before `after` is ignored. None when no row matches."""
    for r in reversed(rows[after:]):
        pos = [i for i, t in enumerate(r.get("ids") or []) if t == IMAGE_ID]
        if len(pos) == IMG1024_IDS:
            return pos[0], pos[-1] + 1
    return None


def vconc_stats(chunks, span):
    """(img_chunks, interleaved, span_chunks, img_span_chunk_interleaved) of the img1024 session: the session with the
    most INKLING2-CHUNK lines in the window (the text rows and img256 are shorter than a chunk)."""
    cnt = {}
    for d in chunks:
        if "sess" in d:
            cnt.setdefault(d["sess"], []).append(d)
    if not cnt:
        return 0, 0, 0, 0
    mine = max(cnt.values(), key=len)
    inter = sum(1 for d in mine if d.get("interleaved") == 1)
    if span is None:
        return len(mine), inter, 0, 0
    sp = [d for d in mine if isinstance(d.get("start"), int) and isinstance(d.get("len"), int)
          and d["start"] < span[1] and d["start"] + d["len"] > span[0]]
    return len(mine), inter, len(sp), int(bool(sp) and all(d.get("interleaved") == 1 for d in sp))


def vconc_line(tag, stats):
    n, i, k, f = stats
    return f"{tag} VCONC img_chunks={n} interleaved={i} span_chunks={k} img_span_chunk_interleaved={f}"


def essay_line(tag, conc):
    return f"{tag} ESSAY completion_tokens={conc[0].get('completion_tokens')},{conc[1].get('completion_tokens')}"


def vision_flags(stats, mb, devmem_ok):
    """Terms beyond passes(): max_batch >= 3, img_chunks >= 2, interleaved >= 1, span chunk interleaved, DEVMEM ok."""
    n, i, _, f = stats
    return {"max_batch3": mb >= MIN_VCONC_BATCH, "img_chunks": n >= 2, "interleaved": i >= 1,
            "span_interleaved": f == 1, "devmem": bool(devmem_ok)}


def verdict(t, mb, stats, devmem_ok):
    """(ok, failed terms): passes("chunk", ...) (ties <= CHUNK_TIES_MAX, max_batch >= 2) plus vision_flags."""
    return ce.passes("chunk", t, mb, vision_flags(stats, mb, devmem_ok))


# ---------------------------------------------------------------- requests

def run_request(base, spec):
    """ce.run_request with usage.completion_tokens kept (non-stream)."""
    import me_radix_hit as rh
    status, resp = me_client.http_json(base + "/v1/chat/completions", ce._body(spec))
    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
        raise DriverError(f"HTTP {status}: {str(resp)[:300]}")
    s = rh.summarize(resp)
    s["prompt_tokens"] = (resp.get("usage") or {}).get("prompt_tokens")
    s["completion_tokens"] = (resp.get("usage") or {}).get("completion_tokens")
    s["cached"] = ce._usage_cached(resp.get("usage"), resp.get("laiath_metrics"))
    s["cancelled"] = False
    return s


def solo_run(base, specs):
    return [run_request(base, dict(s, delay=0, logprobs=True)) for s in specs]


def concurrent_run(base, specs):
    res, errs = [None] * len(specs), []

    def work(i):
        try:
            time.sleep(specs[i].get("delay", 0))
            res[i] = run_request(base, specs[i])
        except Exception as e:  # noqa: BLE001 - reported once below
            errs.append(f"request {i}: {e}")

    ths = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(specs))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=1800)
    if errs or any(t.is_alive() for t in ths):
        raise DriverError("; ".join(errs) or "concurrent request still running after 1800 s")
    return res


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--max-ctx", default="8192")
    ap.add_argument("--pool-blocks", default="520")
    ap.add_argument("--max-concurrent", default="4")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    a.draft = None
    markers = me_client.manifest_markers(json.loads(Path(a.manifest).read_text(encoding="utf-8")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids_path = out / "ids.jsonl"
    os.environ["LAIATH_ME_EXTRA_ARGV"] = server_env_extra(a.mmproj)
    os.environ["LAIATH_DUMP_PROMPT_IDS"] = str(ids_path)
    env = me_client.strip_env(os.environ, allow=("LAIATH_DUMP_PROMPT_IDS",))
    run = ce.Run(a)
    try:
        fx = load_fixtures(a.fixtures, json.loads(Path(a.manifest).read_text(encoding='utf-8')))
        # served device by core uuid before the first server start (RT-62); the server's --device is "0" (Run.start)
        dev, devices = choose_device(run_gpu_free_mem(["--hw"], me_client.runtime_path(env)), 0)
        srv = run.start("server", env=env)
        nonce = f"vconc-{time.time_ns()}"
        filler, ptoks = ce.sized_text(srv.base, lambda t: img1024_messages(fx, t), FILLER_RANGE[0], FILLER_RANGE[1], nonce)
        specs = build_specs(fx, filler)
        solo = solo_run(srv.base, specs)
        c0 = len(srv.snapshot())
        ids0 = len(read_ids_rows(ids_path))
        sampler = Sampler(dev, me_client.runtime_path(env))
        sampler.start()
        try:
            conc = concurrent_run(srv.base, specs)
        finally:
            sampler.stop()
        p = ce.parse_log(run.log(srv)[c0:])
    except ce.DriverError as e:
        print(f"ME_CONC FAIL vision: {e}", flush=True)
        print(f"{a.tag} FAIL driver", flush=True)
        return 1
    finally:
        run.close()
    t = ce.tally(ce.pair_verdicts(None, solo, conc, tie_idx=(3,)))
    leaked = [m for c in conc for m in me_client.scan_markers(c.get("text"), markers)]
    if leaked:
        t = dict(t, diff=t["diff"] + 1)
        print(f"ME_CONC_MARKER leaked={sorted(set(leaked))}", flush=True)
    span = image_span(read_ids_rows(ids_path), ids0)
    stats = vconc_stats(p["chunks"], span)
    dev_ok, dev_suffix = devmem_verdict(dev, devices, sampler.frees, sampler.size)
    print(f"{a.tag} FILLER prompt_tokens={ptoks} span={span}", flush=True)
    print(ce.conc_line("vision", 4, t, p), flush=True)
    print(vconc_line(a.tag, stats), flush=True)
    print(essay_line(a.tag, conc), flush=True)
    print(f"{a.tag} DEVMEM {dev_suffix}", flush=True)
    ok, bad = verdict(t, ce.max_batch(p)[2], stats, dev_ok)
    print(f"{a.tag} PASS" if ok else f"{a.tag} FAIL {' '.join(bad)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
