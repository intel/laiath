#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B-A3B vision matrix driver: radix reuse, batch decode, MTP and DFlash2 with the mmproj loaded.

One server per invocation, one leg per run (`--leg ar-radix|radix-text|batch-mc4|mtp|dflash2`). Every request is greedy,
64 new tokens, thinking off, logprobs with top 2. Pass criterion of every verdict (near-tie rule): the reply equals the
reference token for token, or the first divergent token has a reference top-2 logprob margin below 3.5.

Lines (`Q4V ...`): RADIX image|video|text|text-tail, TEXT-TWIN, REF, BATCH text|mix, SPEC <leg> text|text-plain|image|video, and a
final `Q4V <leg> PASS|FAIL`. Every verdict line carries `margin=` so observed vision margins are logged.
Exit 0 all checks pass, 1 any DIVERGE or a missing evidence line, 75 on server start failure or memory refusal.
Stdlib only; me_client, make_fixtures and vl_video_cache are imported, never edited."""
from __future__ import annotations

import argparse
import glob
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
sys.path.insert(0, str(ME))
sys.path.insert(0, str(HERE))
import me_client  # noqa: E402
import make_fixtures  # noqa: E402
import me_concurrent_eq as ce  # noqa: E402
import vl_video_cache as vl  # noqa: E402

NEAR_TIE_MARGIN = vl.NEAR_TIE_MARGIN
EXIT_INCONCLUSIVE = vl.EXIT_INCONCLUSIVE
MAX_TOKENS = 64
OLD_LEGS = ("ar-radix", "radix-text", "batch-mc4", "mtp", "dflash2")
NEW_LEGS = ("ar-ref", "ar-recheck", "batch", "mtp-batch", "mtp-batch-mix", "video-frames", "mtp-visual", "dflash2-hist",
            "dflash2-visual", "dflash2-multislot", "q36-sweep")
LEGS = OLD_LEGS + NEW_LEGS
REF_LEGS = ("ar-recheck", "mtp-visual", "dflash2-hist", "dflash2-visual", "mtp-batch-mix")
DF2_NEW_LEGS = ("dflash2-hist", "dflash2-visual", "dflash2-multislot")
MODEL_DIR = Path.home() / ".cache" / "laiath-setup" / "models" / "Qwen4-35B-A3B-GGUF"
IMAGE_ROUTE, VIDEO_ROUTE = "q4m_image_ar", "video_route_ar"
# Expected video route per speculative leg: MTP logs only the image-AR line for video (video_route_ar needs a draft spec or
# max-concurrent > 1); DFlash2 adds video_route_ar.
VIDEO_ROUTE_MTP, VIDEO_ROUTE_DF2 = IMAGE_ROUTE, VIDEO_ROUTE
# Per-request log line of a logprobs text request: both engines route any logprobs request to AR.
TEXT_AR_ROUTE = {"mtp": "[q4m_mtp] route=ar reason=logprobs", "dflash2": "route=ar reason=logprobs"}
TEXT_PROMPT = vl.TEXT_PROMPTS[0]
BATCH_TEXTS = (vl.TEXT_PROMPTS[0], vl.TEXT_PROMPTS[1], "Name three rivers in Europe and one fact about each.")
TEXT_SIZE = (1000, 1014)  # served prompt tokens of the radix-text prompt (the 1007-token case)
TAIL = "\n\nNow summarize the passage above in one sentence."
REQUEST_TIMEOUT_S = 900
REFUSAL_RE = re.compile(r"(memory|over-?commit|headroom)", re.I)
DF2_HEADROOM_ENV = "LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB"
DF2_STATS_ENV = "LAIATH_DFLASH2_STATS"
DEFAULT_CTX = 4096
DEFAULT_VIDEO_FRAMES = 8  # frames of the video fixture of the new legs (the old legs keep the 4-frame fixture)
KINDS = ("text", "image", "video")
IMAGE_NAMES = ("img256", "img576", "img1024")  # three distinct image prompts per kind
VIDEO_ALT_PROMPTS = ("Describe the video in one short sentence.", "List the colours that appear in this video.")
FOURTH_TEXT = "Describe in a few sentences how a bicycle works."
TEXT_SET = BATCH_TEXTS + (FOURTH_TEXT,)
CUT_TOKENS = 5  # max_tokens of the image request cut inside a draft window
ORDER_SEQUENCE = (("image", "image", MAX_TOKENS), ("video", "video", MAX_TOKENS), ("text-after-visual", "text", MAX_TOKENS),
                  ("image-resend", "image", MAX_TOKENS), ("image-cut", "image", CUT_TOKENS),
                  ("text-after-cut", "text", MAX_TOKENS), ("image-logprobs", "image", MAX_TOKENS))
SPEC_MARK = "route=spec"
DF2_HIST_RE = re.compile(r"DF2-ACCEPT-HIST n_rounds=(\d+) accept_len_mean=([0-9.]+) per_pos=([0-9.,]+)")
MTP_POS_RE = re.compile(r"MTP-POS rid=(\S+) delta=(-?\d+)")
DF2_BATCH_RE = re.compile(r"DF2-ROUTE\b.*\broute=df2_batch reason=ok")
DF2_ROUTE_RE = re.compile(r"DF2-ROUTE\b.*\broute=(\w+) reason=(\S+)")
DF2_ANY_AR_RE = re.compile(r"DF2-ROUTE\b.*\broute=ar\b")
DF2_WARN_RE = re.compile(r"\[q4m_df2\].*\bwarn=1\b.*\breason=igpu_no_ragged\b")  # the old iGPU AR-fallback warning
DF2_TAG_RE = re.compile(r"DF2-ACCEPT-HIST|DF2-ROUTE")
Q36_DIR = Path.home() / ".cache" / "laiath-setup" / "models" / "Qwen3.6-35B-A3B-GGUF"
Q36_FIXTURES_ENV = "LAIATH_Q36_VIDEO_FIXTURES"
Q36_TIMEOUT_S = 3600


class Inconclusive(Exception):
    pass


class DriverError(Exception):
    pass


# ---------------------------------------------------------------- pure functions

def ref_margin_verdict(ref_tokens, test_tokens):
    """(verdict, first_diff, margin) of two token lists [(token, [(top token, logprob) desc])].

    EQUAL when every token matches (first_diff -1, margin None); at the first divergent index NEAR_TIE when the reference
    top-2 margin there is below NEAR_TIE_MARGIN, else DIVERGE. A missing or blank token list, or a length difference
    with an equal prefix, is DIVERGE."""
    if not any(t[0] for t in ref_tokens) or not any(t[0] for t in test_tokens):
        return "DIVERGE", 0, None
    i = next((k for k, (x, y) in enumerate(zip(ref_tokens, test_tokens)) if x[0] != y[0]), None)
    if i is None:
        if len(ref_tokens) == len(test_tokens):
            return "EQUAL", -1, None
        i = min(len(ref_tokens), len(test_tokens))
        return "DIVERGE", i, None
    m = vl.margin(ref_tokens[i])
    return ("NEAR_TIE" if m < NEAR_TIE_MARGIN else "DIVERGE"), i, m


def fmt_margin(m):
    if m is None:
        return "na"
    return "inf" if m == float("inf") else f"{m:.3f}"


def verdict_ok(v):
    return v in ("EQUAL", "NEAR_TIE")


def count_route(lines, key):
    """Number of server log lines naming the route `key`."""
    return sum(1 for l in lines if key in l)


def route_of(before, after, want=None):
    """Route key whose line count grew between two log snapshots, else `none`. `want` is tried first: a request can emit
    both lines (a video request on a DFlash2 server logs q4m_image_ar and video_route_ar), and the expected one must win."""
    for key in ((want,) if want else ()) + (IMAGE_ROUTE, VIDEO_ROUTE):
        if count_route(after, key) > count_route(before, key):
            return key
    return "none"


def aggregate(verdicts):
    """(ok_n, n, ok) of a list of verdict strings: ok is 1 only when every verdict is EQUAL or NEAR_TIE."""
    n = len(verdicts)
    ok_n = sum(1 for v in verdicts if verdict_ok(v))
    return ok_n, n, int(n > 0 and ok_n == n)


def spec_counters(resp):
    """(drafted, accepted) from laiath_metrics.features: the first key ending in `drafted` / `accepted` that holds an int."""
    try:
        f = resp["laiath_metrics"]["features"] or {}
    except (KeyError, TypeError, AttributeError):
        return None, None

    def pick(suffix):
        for k in sorted(f):
            if k.endswith(suffix) and isinstance(f[k], int) and not isinstance(f[k], bool):
                return f[k]
        return None
    return pick("drafted"), pick("accepted")


def plain_verdict(ref_text, reply_text):
    """Exact-text verdict of a reply without logprobs (no margin exists): EQUAL or DIVERGE, never a near-tie."""
    return "EQUAL" if reply_text == ref_text else "DIVERGE"


def counters_ok(d, a):
    """True only when both spec counters are positive ints (None, 0 and bool are failures)."""
    return all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in (d, a))


def request_kwargs(max_tokens, want_logprobs=True):
    kw = {"temperature": 0, "max_tokens": max_tokens}
    if want_logprobs:
        kw.update({"logprobs": True, "top_logprobs": 2})
    return kw


def fmt_count(n):
    """A spec counter for the log line: `None` (key absent: the engine reports speculation off) stays distinct from 0."""
    return "None" if n is None else str(n)


def matched_of(reply):
    return max(reply["snap"], reply["kv"])


def tokens_to_json(toks):
    return [[t, [[n, lp] for n, lp in tops]] for t, tops in toks]


def tokens_from_json(rows):
    return [(t, [(n, float(lp)) for n, lp in tops]) for t, tops in rows]


def new_lines(before, after):
    """Log lines added between two snapshots (the log is append-only)."""
    return list(after[len(before):])


def parse_df2_hist(lines):
    """[(n_rounds, accept_len_mean, per_pos list)] of the DF2-ACCEPT-HIST lines, in log order."""
    out = []
    for l in lines:
        m = DF2_HIST_RE.search(l)
        if not m:
            continue
        try:
            out.append((int(m.group(1)), float(m.group(2)), [float(v) for v in m.group(3).split(",") if v]))
        except ValueError:  # a torn write left a malformed number: skipped, counted by torn_df2_lines
            continue
    return out


def torn_df2_lines(lines):
    """Number of lines that carry a DF2-ACCEPT-HIST or DF2-ROUTE tag but parse as neither (a write torn by another log line)."""
    n = 0
    for l in lines:
        if not DF2_TAG_RE.search(l):
            continue
        ok_hist = "DF2-ACCEPT-HIST" in l and DF2_HIST_RE.search(l) and parse_df2_hist([l])
        ok_route = "DF2-ROUTE" in l and DF2_ROUTE_RE.search(l)
        if not (ok_hist or ok_route):
            n += 1
    return n


def order_delta_ok(lines):
    """True only when the last MTP-POS line of `lines` parses whole and its delta is 0 (a line split across two writes
    does not parse, so the delta is absent and the check fails)."""
    return last_delta(lines) == 0

def mtp_pos_deltas(lines):
    """Position deltas of the MTP-POS lines, in log order."""
    return [int(m.group(2)) for m in (MTP_POS_RE.search(l) for l in lines) if m]


def last_delta(lines):
    d = mtp_pos_deltas(lines)
    return d[-1] if d else None


def fmt_delta(d):
    return "none" if d is None else str(d)


def ar_lines(lines):
    """Visual AR route lines (image or video) in `lines`."""
    return count_route(lines, IMAGE_ROUTE) + count_route(lines, VIDEO_ROUTE)


def route_marker(new, counters_positive):
    """MTP visual route of one request from its new log lines: `spec` needs the positive `route=spec` marker, positive
    response counters and no AR route line; any AR line is `ar`; neither is `none`."""
    if count_route(new, SPEC_MARK) and counters_positive and not ar_lines(new):
        return "spec"
    return "ar" if ar_lines(new) else "none"


def df2_route(new, n_rounds):
    """DFlash2 route of one request: `spec` when its DF2-ACCEPT-HIST n_rounds is above 0 and no AR route line was added."""
    ar = ar_lines(new) + sum(1 for l in new if DF2_ANY_AR_RE.search(l))
    if n_rounds > 0 and not ar:
        return "spec"
    return "ar" if ar else "none"


def text_ref_verdict(ref, text, allow_prefix=False):
    """(verdict, token index, margin) of a reply without logprobs against a reference {text, toks}: EQUAL on equal text,
    else the first differing character is mapped to the reference token holding it and the reference top-2 margin there
    decides NEAR_TIE (below NEAR_TIE_MARGIN) or DIVERGE. A reply that only stops early is DIVERGE unless `allow_prefix`."""
    rt = ref["text"]
    if text == rt:
        return "EQUAL", -1, None
    if not text or not rt:
        return "DIVERGE", 0, None
    i = next((k for k, (a, b) in enumerate(zip(rt, text)) if a != b), None)
    if i is None:
        if allow_prefix and len(text) < len(rt):
            return "EQUAL", -1, None
        return "DIVERGE", min(len(rt), len(text)), None
    pos = 0
    for k, entry in enumerate(ref["toks"]):
        pos += len(entry[0])
        if i < pos:
            m = vl.margin(entry)
            return ("NEAR_TIE" if m < NEAR_TIE_MARGIN else "DIVERGE"), k, m
    return "DIVERGE", len(ref["toks"]), None


def num_margin(m, toks=()):
    """Numeric margin text for a verdict line: the divergence margin, else (equal replies) the smallest finite top-2 margin
    of the reference tokens, so the observed margin is logged; `0.000` when none exists."""
    if m is not None and m != float("inf"):
        return f"{m:.3f}"
    fin = [vl.margin(t) for t in toks]
    fin = [v for v in fin if v != float("inf")]
    return f"{min(fin):.3f}" if fin else "0.000"


def count_rule(verdicts):
    """(equal, near_tie, diverge, ok): ok only when nothing diverges and EQUAL is a strict majority (3: 3/0 or 2/1)."""
    n = len(verdicts)
    eq = sum(1 for v in verdicts if v == "EQUAL")
    nt = sum(1 for v in verdicts if v == "NEAR_TIE")
    dv = n - eq - nt
    return eq, nt, dv, int(n > 0 and dv == 0 and eq * 2 > n)


def accept_rate(drafted, accepted):
    return (accepted / drafted) if drafted else 0.0


def floor_ok(rate, base_rate, ratio):
    """Accept-floor proxy: rate >= ratio x the text rate of the same run; a zero or missing base is never ok."""
    return int(base_rate > 0 and rate >= ratio * base_rate)


def weighted_mean(rows):
    """Mean of accept_len_mean weighted by n_rounds over [(n_rounds, mean)]; 0.0 without rounds."""
    tot = sum(n for n, _ in rows)
    return sum(n * m for n, m in rows) / tot if tot else 0.0


def mc_tag(mc, max_ctx):
    """`mc=<N>` plus ` ctx=<C>` only when the context differs from the default 4096."""
    return f"mc={mc}" + (f" ctx={max_ctx}" if max_ctx and max_ctx != DEFAULT_CTX else "")


def parse_frames(arg):
    """`8,16` -> [8, 16]; a count outside 1..768 (API limit) or a non-integer raises ValueError."""
    out = [int(t) for t in str(arg).split(",") if t.strip()]
    if not out or any(n < 1 or n > make_fixtures.MAX_VIDEO_FRAMES for n in out):
        raise ValueError(f"frames out of range 1..{make_fixtures.MAX_VIDEO_FRAMES}: {arg}")
    return out


def frames_expected(n, p2, p4):
    """Expected prompt_tokens of an n-frame request (n even: frames merge in pairs) from the 2- and 4-frame requests:
    tokens per temporal group = p4 - p2, so p(n) = p2 + (n/2 - 1) x group."""
    return p2 + (n // 2 - 1) * (p4 - p2)


def frames_ok(n, p, p2, p4, max_ctx):
    return int(n % 2 == 0 and p == frames_expected(n, p2, p4) and 0 < p < max_ctx)


def ref_key(kind, i):
    return f"{kind}{i}"


def ref_for(ref, kind, i=0):
    """Reference of prompt i of a kind: the 9-key file of the ar-ref leg, else the 3-key file of the ar-radix leg."""
    return ref[ref_key(kind, i)] if ref_key(kind, i) in ref else ref[kind]


def parse_free_mb(stdout):
    """Free MiB of the first device MEM line of gpu_free_mem.py output (else the first MEM line), None when unreadable."""
    rows = []
    for l in stdout.splitlines():
        m = re.match(r"MEM \d+ loc=(\w+) free=(\d+)", l)
        if m:
            rows.append((m.group(1), int(m.group(2))))
    if not rows:
        return None
    pick = next((r for r in rows if r[0] == "device"), rows[0])
    return pick[1] // (1024 * 1024)


def free_mb():
    """Free device MiB via .laiath/scripts/gpu_free_mem.py, None when it cannot be read."""
    try:
        p = subprocess.run([sys.executable, str(me_client.REPO / ".laiath" / "scripts" / "gpu_free_mem.py")],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_free_mb(p.stdout)


def fmt_free(mb):
    return "na" if mb is None else str(mb)


LOWMEM_CHUNK = "1024"  # prefill chunk of the big-ctx mix: pf scratch + request workspace scale with the chunk cap
LOWMEM_CUSHION_ENV = "LAIATH_POOL_CUSHION"  # strip_env drops LAIATH_*, so the leg sets it after the strip


def lowmem_leg(leg, max_ctx):
    """True for the big-ctx MTP mix (max-ctx 8192 and 12288): weights 22.6 GB + the default pool cushion 3 leave
    no room for request scratch on a 31 GB UMA box (host OOM). Its reference is the solo reply of the same server, so
    the chunk and pool size do not change the verdict."""
    return leg == "mtp-batch-mix" and (max_ctx or DEFAULT_CTX) != DEFAULT_CTX


def server_argv(leg, mmproj, draft=None, mc=None, max_ctx=None):
    """Argv of one leg. `mc` / `max_ctx` override the slot count and context of the parametrised new legs only."""
    base = ["--mmproj", str(mmproj)]
    slots = ["--max-concurrent", str(mc or 1), "--max-ctx", str(max_ctx or DEFAULT_CTX)]
    if leg == "ar-radix":
        return ["--no-mtp"] + base + ["--max-concurrent", "1", "--max-ctx", "8192"]
    if leg == "radix-text":
        return ["--no-mtp"] + base + ["--max-concurrent", "1", "--max-ctx", "4096", "--prefill-chunk-size", "256"]
    if leg == "batch-mc4":
        return ["--no-mtp"] + base + ["--max-concurrent", "4", "--max-ctx", "4096"]
    if leg == "mtp":
        return base + ["--max-concurrent", "1", "--max-ctx", "8192"]
    if leg == "dflash2":
        # DFlash2 and the embedded NextN MTP head are mutually exclusive at engine init (lib.rs:2694-2700)
        return ["--no-mtp", "--dflash2-draft", str(draft)] + base + ["--max-concurrent", "1", "--max-ctx", "4096"]
    if leg in ("ar-ref", "ar-recheck"):
        return ["--no-mtp"] + base + ["--max-concurrent", "1", "--max-ctx", "4096"]
    if leg == "batch":
        return ["--no-mtp"] + base + slots
    if leg in ("mtp-batch", "mtp-batch-mix"):
        # MTP head on; the big-ctx mix (max-ctx 8192 and 12288) takes the low-memory knob pair so it fits a 31 GB UMA box
        return base + slots + (["--prefill-chunk-size", LOWMEM_CHUNK] if lowmem_leg(leg, max_ctx) else [])
    if leg == "video-frames":
        return ["--no-mtp"] + base + ["--max-concurrent", "1", "--max-ctx", str(max_ctx or 8192)]
    if leg == "mtp-visual":
        return base + ["--max-concurrent", "1", "--max-ctx", str(max_ctx or 8192)]
    if leg in ("dflash2-hist", "dflash2-visual"):
        return ["--no-mtp", "--dflash2-draft", str(draft)] + base + ["--max-concurrent", "1", "--max-ctx", str(max_ctx or DEFAULT_CTX)]
    if leg == "dflash2-multislot":
        return ["--no-mtp", "--dflash2-draft", str(draft)] + base + slots
    raise ValueError(leg)


DRAFT_DIR = Path.home() / "models-q4pv"  # where the DFlash2 draft checkpoint lives on the PTL box (not under MODEL_DIR)
_LATER_SHARD = re.compile(r"-0*([2-9]|[1-9][0-9]+)-of-0*\d+\.gguf$")


def resolve_models(gguf, mmproj, draft=None, model_dir=MODEL_DIR, draft_dirs=None):
    """`auto` -> file under the model directory; returns (gguf, mmproj, draft) or raises Inconclusive on a missing file.
    A split model resolves to its first shard (laiath-api takes `--gguf <first shard>`); later shards, mmproj, draft and
    decoy directories are skipped. The draft is searched in `draft_dirs` (default: model_dir, then DRAFT_DIR)."""
    d = Path(model_dir)

    def find(root, pats, skip=()):
        for p in pats:
            for f in sorted(glob.glob(str(Path(root) / p))):
                b = os.path.basename(f)
                if _LATER_SHARD.search(b) or any(s in b.lower() for s in skip):
                    continue
                return f
        return None
    g = find(d, ["UD-Q4_K_M/*UD-Q4_K_M*.gguf", "*UD-Q4_K_M*.gguf"], skip=("mmproj", "dflash", "mtp")) if gguf == "auto" else gguf
    m = str(d / "mmproj-BF16.gguf") if mmproj == "auto" else mmproj
    dr = draft
    if draft == "auto":
        dr = None
        for dd in (draft_dirs if draft_dirs is not None else (d, DRAFT_DIR)):
            dr = find(dd, ["*dflash*.gguf", "*DFlash*.gguf"])
            if dr:
                break
    for what, p in (("gguf", g), ("mmproj", m)):
        if not p or not Path(p).exists():
            raise Inconclusive(f"{what}-not-found-in-{d}")
    return g, m, dr


# ---------------------------------------------------------------- requests

class Ctx:
    def __init__(self, srv, fx_dir, frames=None):
        self.srv = srv
        self.base = srv.base
        self.fx = {r["name"]: r for r in me_client.read_fixture_table(fx_dir)}
        v = json.loads((Path(fx_dir) / "video.json").read_text(encoding="utf-8"))
        self.urls = [me_client.data_url(Path(fx_dir) / (n + ".png")) for n in v["frames"]]
        self.fps = v["fps"]
        self.video_prompts = [v["prompt"]] + list(VIDEO_ALT_PROMPTS)
        self.expect_regex = v.get("expect_regex") or make_fixtures.VIDEO_REGEX
        self.video = self.video_msg(len(self.urls) if frames is None else frames)
        self.images = [me_client.image_message(self.fx[n]["path"], self.fx[n]["prompt"]) for n in IMAGE_NAMES if n in self.fx]
        self.image = me_client.image_message(self.fx["img256"]["path"], self.fx["img256"]["prompt"])
        self.failed = []
        self.opts = None  # parsed CLI arguments, set by main for the parametrised legs

    def video_msg(self, n, i=0):
        """Video message of the first n frames with video prompt i."""
        n = min(n, len(self.urls))
        return vl.video_message(vl.video_part(self.urls[:n], self.fps, list(range(n)), n), self.video_prompts[i])

    def prompt(self, kind, i=0):
        """Messages of prompt i (0..2) of a kind."""
        if kind == "text":
            return ce.user(TEXT_SET[i])
        if kind == "image":
            return [self.images[i]]
        return [self.video_msg(len(self.urls), i)]

    def messages(self, kind):
        return {"text": ce.user(TEXT_PROMPT), "image": [self.image], "video": [self.video]}[kind]

    def body(self, messages, extras=None, max_tokens=MAX_TOKENS, want_logprobs=True):
        kw = request_kwargs(max_tokens, want_logprobs)
        if extras:
            kw["extras"] = extras
        return me_client.chat_body(messages, enable_thinking=False, **kw)

    def ask(self, messages, extras=None, max_tokens=MAX_TOKENS, want_logprobs=True):
        """(reply, resp, seconds). A memory refusal is Inconclusive, any other non-200 status a DriverError."""
        t0 = time.time()
        try:
            status, resp = me_client.http_json(self.base + "/v1/chat/completions", self.body(messages, extras, max_tokens, want_logprobs))
        except OSError as e:  # a server that died mid-run is a failure, not an inconclusive start
            raise DriverError(f"request failed (server down?): {e}") from e
        dt = time.time() - t0
        if status != 200:
            msg = str(resp)[:300]
            if REFUSAL_RE.search(msg):
                raise Inconclusive(f"memory-refusal HTTP {status}: {msg}")
            raise DriverError(f"HTTP {status}: {msg}")
        return vl.reply_from(status, resp), resp, dt

    def cold(self, messages):
        return self.ask(messages, extras=ce.DISABLE_RADIX)

    def lines(self):
        time.sleep(1.0)  # log-pump lag
        return self.srv.snapshot()

    def check_faults(self):
        f = me_client.fault_lines(self.srv.snapshot())
        if f:
            raise DriverError(f"GPU fault line: {f[0][:200]}")

    def verdict_line(self, head, ref, test, tail=""):
        v, i, m = ref_margin_verdict(ref["toks"], test["toks"])
        print(f"Q4V {head} verdict={v} margin={fmt_margin(m)} first_diff={i}{tail}", flush=True)
        if not verdict_ok(v):
            self.failed.append(head)
        return v


# ---------------------------------------------------------------- legs

def leg_ar_radix(x, out):
    # text twin: refseq/qwen4_35b_a3b.json holds prompt ids and continuation ids only (no logprobs, no chat messages), so it
    # cannot be sent as is; the reference is the first cold run of the same server (ref=same-server-cold).
    ref = {}
    cold_t, _, _ = x.cold(x.messages("text"))
    twin, _, dt = x.ask(x.messages("text"))
    tps = twin["completion_tokens"] / dt if dt > 0 else 0.0
    ref["text"] = cold_t
    tv, _, tm = ref_margin_verdict(cold_t["toks"], twin["toks"])
    print(f"Q4V TEXT-TWIN verdict={tv} tps={tps:.2f} margin={fmt_margin(tm)} ref=same-server-cold", flush=True)
    if not verdict_ok(tv):
        x.failed.append("TEXT-TWIN")
    for kind in ("image", "video"):
        msgs = x.messages(kind)
        cold, _, _ = x.cold(msgs)
        x.ask(msgs)  # populate
        before = x.lines()
        hit, _, _ = x.ask(msgs)
        route = route_of(before, x.lines())
        m = matched_of(hit)
        v = x.verdict_line(f"RADIX {kind} matched={m}", cold, hit, f" route={route}")
        if m <= 0:
            x.failed.append(f"RADIX {kind} matched=0")
        ref[kind] = cold
        x.check_faults()
    out.mkdir(parents=True, exist_ok=True)
    blob = {k: {"text": r["text"], "toks": tokens_to_json(r["toks"])} for k, r in ref.items()}
    (out / "ref.json").write_text(json.dumps(blob), encoding="utf-8")
    print(f"Q4V REF written={len(blob)}", flush=True)


def leg_radix_text(x, out):
    wrap = ce.user
    text, ptoks = ce.sized_text(x.base, wrap, TEXT_SIZE[0], TEXT_SIZE[1], f"q4v-{time.time_ns()}")
    print(f"Q4V TEXT prompt_tokens={ptoks}", flush=True)
    for head, msgs in (("text", wrap(text)), ("text-tail", wrap(text + TAIL))):
        cold, _, _ = x.cold(msgs)
        if head == "text":
            x.ask(msgs)  # populate; the tail request then reuses the prefix of this insert
            hit, _, _ = x.ask(msgs)
        else:
            hit, _, _ = x.ask(msgs)
        m = matched_of(hit)
        x.verdict_line(f"RADIX {head} matched={m}", cold, hit)
        if m <= 0:
            x.failed.append(f"RADIX {head} matched=0")
        x.check_faults()


def run_concurrent(x, specs):
    """Replies of specs (messages lists) sent at once; a thread alive after REQUEST_TIMEOUT_S is a hang (DriverError)."""
    res, errs = [None] * len(specs), []

    def work(i):
        try:
            res[i] = x.ask(specs[i], extras=ce.DISABLE_RADIX)[0]
        except Exception as e:  # noqa: BLE001 - reported once below
            errs.append(f"request {i}: {e}")
    ths = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(specs))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=REQUEST_TIMEOUT_S)
    if any(t.is_alive() for t in ths):
        raise DriverError(f"hang: request still running after {REQUEST_TIMEOUT_S} s")
    if errs:
        raise DriverError("; ".join(errs))
    return res


def leg_batch(x, out):
    for head, specs in (("text", [ce.user(t) for t in BATCH_TEXTS]),
                        ("mix", [[x.image], [x.video], ce.user(BATCH_TEXTS[2])])):
        solo = [x.cold(s)[0] for s in specs]
        x.check_faults()
        before = x.lines()
        conc = run_concurrent(x, specs)
        after = x.lines()
        verdicts = []
        for i, (s, c) in enumerate(zip(solo, conc)):
            v, fd, m = ref_margin_verdict(s["toks"], c["toks"])
            print(f"Q4V BATCH-REQ {head} idx={i} verdict={v} margin={fmt_margin(m)} first_diff={fd}", flush=True)
            verdicts.append(v)
        ok_n, n, ok = aggregate(verdicts)
        extra = ""
        if head == "mix":
            ia = count_route(after, IMAGE_ROUTE) - count_route(before, IMAGE_ROUTE)
            va = count_route(after, VIDEO_ROUTE) - count_route(before, VIDEO_ROUTE)
            extra = f" image_ar={ia} video_ar={va}"
            if ia <= 0 or va <= 0:
                ok = 0
        print(f"Q4V BATCH {head} verdicts={ok_n}/{n} ok={ok}{extra}", flush=True)
        if x.opts is not None and x.opts.leg == "batch":  # new line beside the old one: the mc (and ctx) point is named
            print(f"Q4V BATCH {mc_tag(x.opts.mc, x.opts.max_ctx)} {head} verdicts={ok_n}/{n} ok={ok}{extra}", flush=True)
        if not ok:
            x.failed.append(f"BATCH {head}")
        x.check_faults()


def load_ref(out):
    p = Path(out) / "ref.json"
    if not p.exists():
        raise Inconclusive(f"reference-file-missing {p}")
    blob = json.loads(p.read_text(encoding="utf-8"))
    return {k: {"text": v["text"], "toks": tokens_from_json(v["toks"])} for k, v in blob.items()}


def plain_text_counters(x, ref, name):
    """Plain greedy text request (no logprobs, so the engine may draft): reference text and positive drafted/accepted."""
    r, resp, _ = x.ask(x.messages("text"), want_logprobs=False)
    d, a = spec_counters(resp)
    v = plain_verdict(ref["text"]["text"], r["text"])
    print(f"Q4V SPEC {name} text-plain verdict={v} drafted={fmt_count(d)} accepted={fmt_count(a)}", flush=True)
    if v != "EQUAL":
        x.failed.append(f"SPEC {name} text-plain")
    if not counters_ok(d, a):
        x.failed.append(f"SPEC {name} text-plain counters")


def leg_spec(name):
    video_want = VIDEO_ROUTE_MTP if name == "mtp" else VIDEO_ROUTE_DF2

    def run(x, out):
        ref = load_ref(out)
        for kind in ("text", "image", "video"):
            before = x.lines()
            r, resp, _ = x.ask(x.messages(kind))
            after = x.lines()
            if kind == "text":
                key = TEXT_AR_ROUTE[name]
                ok = route_of(before, after, key) == key
                if not ok:  # no per-request line seen: AR only when the reply carries no draft activity
                    d, a = spec_counters(resp)
                    ok = not d and not a
                tail = " route=ar" if ok else " route=none"
                if not ok:
                    x.failed.append(f"SPEC {name} text route")
            else:
                want = IMAGE_ROUTE if kind == "image" else video_want
                route = route_of(before, after, want)
                tail = f" route={route}"
                if route != want:
                    x.failed.append(f"SPEC {name} {kind} route")
            v, fd, m = ref_margin_verdict(ref[kind]["toks"], r["toks"])
            print(f"Q4V SPEC {name} {kind} verdict={v} margin={fmt_margin(m)}{tail}", flush=True)
            if not verdict_ok(v):
                x.failed.append(f"SPEC {name} {kind}")
            x.check_faults()
            if kind == "text":
                plain_text_counters(x, ref, name)
                x.check_faults()
    return run


# ---------------------------------------------------------------- new legs (coverage follow-up)

def run_concurrent_full(x, specs, want_logprobs=False):
    """[(reply, response)] of specs sent at once without logprobs (so the engine may draft), radix off; a thread alive after
    REQUEST_TIMEOUT_S is a hang (DriverError)."""
    res, errs = [None] * len(specs), []

    def work(i):
        try:
            r, resp, _ = x.ask(specs[i], extras=ce.DISABLE_RADIX, want_logprobs=want_logprobs)
            res[i] = (r, resp)
        except Exception as e:  # noqa: BLE001 - reported once below
            errs.append(f"request {i}: {e}")
    ths = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(specs))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=REQUEST_TIMEOUT_S)
    if any(t.is_alive() for t in ths):
        raise DriverError(f"hang: request still running after {REQUEST_TIMEOUT_S} s")
    if errs:
        raise DriverError("; ".join(errs))
    return res


def leg_ar_ref(x, out):
    """AR reference writer: 3 distinct prompts per kind with top-2 logprobs, written to ref.json (9 refs)."""
    ref = {}
    for kind in KINDS:
        for i in range(3):
            before = x.lines()
            r, resp, _ = x.ask(x.prompt(kind, i))
            new = new_lines(before, x.lines())
            ref[ref_key(kind, i)] = r
            if not r["text"].strip() or not r["toks"]:
                x.failed.append(f"REF {kind}{i} empty")
            if kind != "text":  # negative control of the route=spec parsers: AR line, zero draft counters
                d, a = spec_counters(resp)
                route = "spec" if (d or a) else ("ar" if ar_lines(new) else "none")
                print(f"Q4V REF-AR {kind} route={route} drafted={d or 0} accepted={a or 0} idx={i}", flush=True)
                if route != "ar":
                    x.failed.append(f"REF-AR {kind}{i} route")
            x.check_faults()
    out.mkdir(parents=True, exist_ok=True)
    blob = {k: {"text": r["text"], "toks": tokens_to_json(r["toks"])} for k, r in ref.items()}
    (out / "ref.json").write_text(json.dumps(blob), encoding="utf-8")
    mb = x.opts.free_mb if x.opts is not None else None
    print(f"Q4V REF written={len(blob)} free_mb={fmt_free(mb)}", flush=True)
    if mb is None:
        x.failed.append("free_mb unreadable")


def leg_ar_recheck(x, out):
    ref = load_ref(out)
    for kind in ("image", "video"):
        before = x.lines()
        r, _, _ = x.ask(x.prompt(kind, 0))
        new = new_lines(before, x.lines())
        rf = ref_for(ref, kind, 0)
        v, fd, m = ref_margin_verdict(rf["toks"], r["toks"])
        route = "ar" if ar_lines(new) else "none"
        print(f"Q4V AR-RECHECK {kind} verdict={v} margin={num_margin(m, rf['toks'])} route={route}", flush=True)
        if not verdict_ok(v) or route != "ar":
            x.failed.append(f"AR-RECHECK {kind}")
        x.check_faults()


def spec_rows(x, ref, kind, n, max_tokens=MAX_TOKENS):
    """One no-logprobs request per prompt of a kind (the engine may draft): verdict against the reference by text, own
    counters, new log lines and the MTP-POS delta of that request."""
    rows = []
    for i in range(n):
        before = x.lines()
        r, resp, _ = x.ask(x.prompt(kind, i), max_tokens=max_tokens, want_logprobs=False)
        new = new_lines(before, x.lines())
        v, fd, m = text_ref_verdict(ref_for(ref, kind, i), r["text"])
        d, a = spec_counters(resp)
        rows.append({"v": v, "m": m, "d": d or 0, "a": a or 0, "new": new, "reply": r, "delta": last_delta(new)})
        x.check_faults()
    return rows


def totals(rows):
    return sum(r["d"] for r in rows), sum(r["a"] for r in rows)


def leg_mtp_visual(x, out):
    o = x.opts
    ref = load_ref(out)
    kinds = [k for k in o.kinds.split(",") if k]
    n = max(1, min(o.n_prompts, 3))
    visual = [k for k in ("image", "video") if k in kinds]
    text_rate = 0.0
    if "text" in kinds or visual:
        rows = spec_rows(x, ref, "text", n)
        td, ta = totals(rows)
        text_rate = accept_rate(td, ta)
        eq, nt, dv, ok = count_rule([r["v"] for r in rows])
        print(f"Q4V SPEC mtp text equal={eq}/{n} near_tie={nt} accept_rate={text_rate:.3f} drafted={td} accepted={ta}", flush=True)
        if not ok or not counters_ok(td, ta):
            x.failed.append("SPEC mtp text")
    for kind in visual:
        rows = spec_rows(x, ref, kind, n)
        d, a = totals(rows)
        rate, rej = accept_rate(d, a), d - a
        eq, nt, dv, ok = count_rule([r["v"] for r in rows])
        fl = floor_ok(rate, text_rate, o.accept_floor_ratio)
        routes = {route_marker(r["new"], counters_ok(r["d"], r["a"])) for r in rows}
        route = routes.pop() if len(routes) == 1 else "mixed"
        deltas = ",".join(fmt_delta(r["delta"]) for r in rows)
        print(f"Q4V SPEC mtp {kind} equal={eq}/{n} near_tie={nt} accept_rate={rate:.3f} text_rate={text_rate:.3f} floor_ok={fl} "
              f"drafted={d} accepted={a} rejected={rej} route={route} delta={deltas}", flush=True)
        if not ok or not fl or not counters_ok(d, a) or rej <= 0 or route != "spec":
            x.failed.append(f"SPEC mtp {kind}")
    if "order" in kinds:
        mtp_order(x, ref)


def mtp_order(x, ref):
    """image, video, text, image re-send (radix cold by design), image cut mid-draft, text, then the logprobs image request."""
    res = {}
    for name, kind, max_tokens in ORDER_SEQUENCE:
        lp = name == "image-logprobs"
        before = x.lines()
        r, resp, _ = x.ask(x.prompt(kind, 0), max_tokens=max_tokens, want_logprobs=lp)
        new = new_lines(before, x.lines())
        rf = ref_for(ref, kind, 0)
        if lp:
            v, _, m = ref_margin_verdict(rf["toks"], r["toks"])
        else:
            v, _, m = text_ref_verdict(rf, r["text"], allow_prefix=(name == "image-cut"))
        d, a = spec_counters(resp)
        res[name] = {"v": v, "margin": num_margin(m, rf["toks"]), "d": d or 0, "a": a or 0, "new": new,
                     "route": route_marker(new, counters_ok(d, a)), "delta": last_delta(new),
                     "hit": int(bool(r["radix_hit"]) or matched_of(r) > 0),
                     "cold": int(any("radix route=cold reason=images" in l for l in new))}
        if not verdict_ok(v):
            x.failed.append(f"ORDER {name} verdict")
        x.check_faults()
    for name in ("image", "video"):
        q = res[name]
        print(f"Q4V ORDER {name} verdict={q['v']} margin={q['margin']} route={q['route']}", flush=True)
        if q["route"] != "spec":
            x.failed.append(f"ORDER {name} route")
    q = res["text-after-visual"]
    print(f"Q4V ORDER text-after-visual verdict={q['v']} margin={q['margin']} delta={fmt_delta(q['delta'])} "
          f"drafted={q['d']} accepted={q['a']}", flush=True)
    if not order_delta_ok(q["new"]) or not counters_ok(q["d"], q["a"]):
        x.failed.append("ORDER text-after-visual delta or counters")
    q = res["image-resend"]
    print(f"Q4V ORDER image-resend verdict={q['v']} margin={q['margin']} radix_cold={q['cold']} route={q['route']}", flush=True)
    if not q["cold"] or q["route"] != "spec":
        x.failed.append("ORDER image-resend cold or route")
    cut, after = res["image-cut"], res["text-after-cut"]
    print(f"Q4V ORDER image-cut verdict={cut['v']} text_after={after['v']} delta={fmt_delta(after['delta'])}", flush=True)
    if not order_delta_ok(after["new"]):
        x.failed.append("ORDER text-after-cut delta")
    q = res["image-logprobs"]
    route = "ar" if count_route(q["new"], IMAGE_ROUTE) else "none"
    reason = f" reason={IMAGE_ROUTE}" if route == "ar" else ""
    print(f"Q4V SPEC mtp image-logprobs route={route}{reason} verdict={q['v']} margin={q['margin']}", flush=True)
    if route != "ar":
        x.failed.append("SPEC mtp image-logprobs route")


def leg_mtp_batch(x, out):
    """Concurrent text requests at 2..mc in flight on the MTP-on server: each equals its solo reply (the solo logprobs request
    takes the AR route and carries the margins), drafting counters above 0."""
    for n in range(2, x.opts.mc + 1):
        specs = [ce.user(t) for t in TEXT_SET[:n]]
        solo = [x.ask(s, extras=ce.DISABLE_RADIX)[0] for s in specs]
        x.check_faults()
        conc = run_concurrent_full(x, specs)
        verdicts, drafted, accepted = [], 0, 0
        for s, (c, resp) in zip(solo, conc):
            v, _, _ = text_ref_verdict(s, c["text"])
            verdicts.append(v)
            d1, a1 = spec_counters(resp)
            drafted += d1 or 0
            accepted += a1 or 0
        ok_n, tot, ok = aggregate(verdicts)
        if drafted <= 0 or accepted < 1:
            ok = 0
        print(f"Q4V MTP-BATCH text n={n} verdicts={ok_n}/{tot} ok={ok} drafted={drafted} accepted={accepted}", flush=True)
        if not ok:
            x.failed.append(f"MTP-BATCH text n={n}")
        x.check_faults()


def mix_rows(x, mc, ctx, big):
    """[(name, messages, kind)] of the mixed concurrent rows. Small points: image+text (mc 2), image+video+text (mc 3).
    Large-context points: text rows and image+text rows whose prompts are about 3/4 of the context."""
    if not big:
        rows = [("image", x.prompt("image", 0), "image")]
        if mc >= 3:
            rows.append(("video", x.prompt("video", 0), "video"))
        return rows + [("text", x.prompt("text", 0), "text")]
    lo = int(ctx * 0.75) + 64
    rows = []
    for name, kind, img in (("text-a", "text", None), ("text-b", "text", None), ("image-a", "image", "img256"),
                            ("image-b", "image", "img576"))[:mc]:
        text, _ = ce.sized_text(x.base, ce.user, lo, lo + 300, f"q4v-{name}-{time.time_ns()}")
        msgs = ce.user(text) if img is None else [me_client.image_message(x.fx[img]["path"], text)]
        rows.append((name, msgs, kind))
    return rows


def leg_mtp_batch_mix(x, out):
    o = x.opts
    ctx = o.max_ctx or DEFAULT_CTX
    big = ctx != DEFAULT_CTX
    ref = None if big else load_ref(out)
    rows = mix_rows(x, o.mc, ctx, big)
    specs = [r[1] for r in rows]
    if big:  # the reference is the solo reply of the same MTP-on server (logprobs request: AR route, margins)
        refs = [x.ask(s, extras=ce.DISABLE_RADIX)[0] for s in specs]
    else:
        refs = [ref_for(ref, kind, 0) for _, _, kind in rows]
    x.check_faults()
    before = x.lines()
    conc = run_concurrent_full(x, specs)
    new = new_lines(before, x.lines())
    verdicts, drafted, accepted, ptoks = [], 0, 0, []
    for (name, _, kind), rf, (c, resp) in zip(rows, refs, conc):
        v, _, m = text_ref_verdict(rf, c["text"])
        verdicts.append(v)
        ptoks.append(c["prompt_tokens"])
        if kind == "text":
            d1, a1 = spec_counters(resp)
            drafted += d1 or 0
            accepted += a1 or 0
        print(f"Q4V MTP-BATCH-REQ {name} verdict={v} margin={num_margin(m, rf['toks'])} prompt_tokens={c['prompt_tokens']}", flush=True)
    ok_n, n, ok = aggregate(verdicts)
    ia, va = count_route(new, IMAGE_ROUTE), count_route(new, VIDEO_ROUTE)
    has_video = any(k == "video" for _, _, k in rows)
    if drafted <= 0 or accepted < 1 or ia <= 0 or (has_video and va <= 0):
        ok = 0
    extra = f" video_ar={va}" if has_video else ""
    if big:
        pmin = min(ptoks)
        if pmin < int(ctx * 0.75):
            ok = 0
        print(f"Q4V MTP-BATCH mix mc={o.mc} ctx={ctx} prompt_tokens_min={pmin} ok={ok} drafted={drafted} image_ar={ia}{extra} accepted={accepted}", flush=True)
    else:
        print(f"Q4V MTP-BATCH mix mc={o.mc} n={n} ok={ok} drafted={drafted} image_ar={ia}{extra} accepted={accepted}", flush=True)
    if not ok:
        x.failed.append("MTP-BATCH mix")
    x.check_faults()


def leg_video_frames(x, out):
    o = x.opts
    counts = parse_frames(o.frames or "8,16")
    max_ctx = o.max_ctx or 8192
    pt = {}
    for n in (2, 4):  # anchors of the temporal-group formula
        pt[n] = x.cold([x.video_msg(n)])[0]["prompt_tokens"]
    for n in counts:
        msgs = [x.video_msg(n)]
        cold, _, _ = x.cold(msgs)
        x.ask(msgs)  # populate
        hit, _, _ = x.ask(msgs)
        v, fd, m = ref_margin_verdict(cold["toks"], hit["toks"])
        p = cold["prompt_tokens"]
        fok = frames_ok(n, p, pt[2], pt[4], max_ctx)
        cok = int(bool(re.search(x.expect_regex, cold["text"])))
        mh = matched_of(hit)
        print(f"Q4V FRAMES n={n} prompt_tokens={p} formula_ok={fok} content_ok={cok} verdict={v} "
              f"margin={num_margin(m, cold['toks'])} matched={mh}", flush=True)
        if not (fok and cok and verdict_ok(v) and mh > 0):
            x.failed.append(f"FRAMES n={n}")
        x.check_faults()


def wait_new(x, before, pred, tries=15):
    """New log lines since `before` once pred(new) holds (at most `tries` polls of about 1 s, then whatever was seen)."""
    new = []
    for _ in range(tries):
        new = new_lines(before, x.lines())
        if pred(new):
            break
    return new


def df2_rows(x, ref, kind, n):
    """One no-logprobs request per prompt on a DFlash2 server: verdict, per-request n_rounds and accept_len_mean (log delta
    of the DF2-ACCEPT-HIST line), route and MTP-POS delta."""
    rows = []
    for i in range(n):
        before = x.lines()
        r, _, _ = x.ask(x.prompt(kind, i), want_logprobs=False)
        new = wait_new(x, before, lambda l: bool(parse_df2_hist(l)))
        h = parse_df2_hist(new)
        nr, mean = (h[-1][0], h[-1][1]) if h else (0, 0.0)
        v, k, m = text_ref_verdict(ref_for(ref, kind, i), r["text"])
        rows.append({"v": v, "k": k, "ref": ref_for(ref, kind, i)["text"], "m": m, "nr": nr, "mean": mean, "new": new, "reply": r, "delta": last_delta(new),
                     "route": df2_route(new, nr)})
        x.check_faults()
    return rows


def df2_summary(rows):
    return sum(r["nr"] for r in rows), weighted_mean([(r["nr"], r["mean"]) for r in rows])


def leg_dflash2_hist(x, out):
    ref = load_ref(out)
    row = df2_rows(x, ref, "text", 1)[0]
    h = parse_df2_hist(row["new"])
    rf = ref_for(ref, "text", 0)
    torn = torn_df2_lines(row["new"])
    print(f"Q4V DF2-HIST torn_lines={torn}", flush=True)
    if h and h[-1][0] > 0 and h[-1][1] > 0:
        nr, mean, per = h[-1]
        print(f"Q4V DF2-HIST text n_rounds={nr} accept_len_mean={mean:.3f} per_pos=[{','.join(f'{p:.3f}' for p in per)}]", flush=True)
    else:
        x.failed.append("DF2-HIST no histogram line, n_rounds 0 or accept_len_mean 0")
    print(f"Q4V SPEC dflash2 text verdict={row['v']} margin={num_margin(row['m'], rf['toks'])}", flush=True)
    if not verdict_ok(row["v"]):
        x.failed.append("SPEC dflash2 text")


def leg_dflash2_visual(x, out):
    o = x.opts
    ref = load_ref(out)
    kinds = [k for k in o.kinds.split(",") if k]
    n = max(1, min(o.n_prompts, 3))
    trows = df2_rows(x, ref, "text", n)
    tn, text_mean = df2_summary(trows)
    eq, nt, dv, ok = count_rule([r["v"] for r in trows])
    if "text" in kinds:
        print(f"Q4V SPEC dflash2 text equal={eq}/{n} near_tie={nt} n_rounds={tn} accept_len_mean={text_mean:.3f}", flush=True)
        if not ok or any(r["nr"] <= 0 or r["mean"] <= 0 for r in trows):
            x.failed.append("SPEC dflash2 text")
    for kind in [k for k in ("image", "video") if k in kinds]:
        rows = df2_rows(x, ref, kind, n)
        nr, mean = df2_summary(rows)
        eq, nt, dv, ok = count_rule([r["v"] for r in rows])
        fl = int(text_mean > 0 and mean >= o.accept_floor_ratio * text_mean)
        routes = {r["route"] for r in rows}
        route = routes.pop() if len(routes) == 1 else "mixed"
        for i, r in enumerate(rows):  # per-prompt diagnostics (no verdict use)
            print(f"Q4V SPEC dflash2 {kind} row={i} verdict={r['v']} margin={fmt_margin(r['m'])} n_rounds={r['nr']} route={r['route']} "
              f"div_tok={r['k']} ref_len={len(r['ref'])} reply_len={len(r['reply']['text'])} "
              f"ref_head={r['ref'][:70]!r} reply_head={r['reply']['text'][:70]!r}", flush=True)
        print(f"Q4V SPEC dflash2 {kind} equal={eq}/{n} near_tie={nt} n_rounds={nr} accept_len_mean={mean:.3f} "
              f"text_mean={text_mean:.3f} floor_ok={fl} route={route}", flush=True)
        if not ok or not fl or route != "spec" or any(r["nr"] <= 0 or r["mean"] <= 0 for r in rows):
            x.failed.append(f"SPEC dflash2 {kind}")
        if kind == "image":
            resend = df2_rows(x, ref, "image", 1)[0]
            after = df2_rows(x, ref, "text", 1)[0]
            print(f"Q4V SPEC dflash2 order image-resend={resend['v']} text-after={after['v']} delta={fmt_delta(after['delta'])}", flush=True)
            if not (verdict_ok(resend["v"]) and verdict_ok(after["v"])) or after["delta"] != 0:
                x.failed.append("SPEC dflash2 order")


def df2_usage_mismatch(resps):
    """Responses whose `usage.route` is not exactly df2_batch or whose `usage.route_reason` is not exactly ok; an
    absent field counts (the engine records a route for every Qwen4Moe request on this leg, so absence means the route
    was lost between the engine and the API)."""
    bad = 0
    for r in resps:
        u = (r or {}).get("usage") or {}
        if u.get("route") != "df2_batch" or u.get("route_reason") != "ok":
            bad += 1
    return bad


def leg_dflash2_multislot(x, out):
    """--no-mtp with the draft at mc > 1 on the iGPU: serves concurrent text requests on the batched DFlash2 engine; the
    route is read from DF2-ROUTE (an absent line is route=none, never `df2_batch`)."""
    mc = x.opts.mc
    specs = [ce.user(t) for t in TEXT_SET[:mc]]
    solo = [x.ask(s, extras=ce.DISABLE_RADIX)[0] for s in specs]
    x.check_faults()
    before = x.lines()
    conc = run_concurrent_full(x, specs)
    new = wait_new(x, before, lambda l: sum(1 for t in l if DF2_BATCH_RE.search(t)) >= len(specs), tries=5)
    verdicts = [text_ref_verdict(s, c["text"])[0] for s, (c, _) in zip(solo, conc)]
    ok_n, n, ok = aggregate(verdicts)
    route_n = sum(1 for t in new if DF2_BATCH_RE.search(t))
    route = "df2_batch" if route_n >= len(specs) else "none"
    warn = int(any(DF2_WARN_RE.search(t) for t in x.srv.snapshot()))
    usage_bad = df2_usage_mismatch([resp for _, resp in conc])
    torn = torn_df2_lines(new)
    print(f"Q4V DF2-MULTI mc={mc} verdicts={ok_n}/{n} ok={ok} route={route} route_lines={route_n} torn_lines={torn}", flush=True)
    u0 = ((conc[0][1] or {}).get("usage") or {}) if conc else {}
    print(f"Q4V DF2-MULTI warn={warn} usage_route_mismatch={usage_bad} route={u0.get('route')!r} "
          f"route_reason={u0.get('route_reason')!r}", flush=True)
    if not ok:
        x.failed.append("DF2-MULTI replies")
    if route != "df2_batch":
        x.failed.append(f"DF2-MULTI route: {route_n} of {len(specs)} per-request `DF2-ROUTE route=df2_batch reason=ok` stderr lines")
    if usage_bad:
        x.failed.append(f"DF2-MULTI usage.route/route_reason: {usage_bad} response(s) lack or report a value other than df2_batch/ok")
    if warn:
        x.failed.append("DF2-MULTI warn: the old AR-fallback warning `[q4m_df2] warn=1 ... reason=igpu_no_ragged` is in the server log")
    x.check_faults()


LEG_FN = {"ar-radix": leg_ar_radix, "radix-text": leg_radix_text, "batch-mc4": leg_batch,
          "mtp": leg_spec("mtp"), "dflash2": leg_spec("dflash2"),
          "ar-ref": leg_ar_ref, "ar-recheck": leg_ar_recheck, "batch": leg_batch, "mtp-batch": leg_mtp_batch,
          "mtp-batch-mix": leg_mtp_batch_mix, "video-frames": leg_video_frames, "mtp-visual": leg_mtp_visual,
          "dflash2-hist": leg_dflash2_hist, "dflash2-visual": leg_dflash2_visual, "dflash2-multislot": leg_dflash2_multislot}


# ---------------------------------------------------------------- Qwen3.6 sweep

Q36_REFUSAL = "mutually exclusive per model"
Q36_MTPLEG = re.compile(r"VLC MTPLEG .*need=1 fired=[1-9]\d* off_fired=\d+ drafted=[1-9]\d*")  # field order of vl_video_cache.py mtp_leg_line


def q36_verdict(name, rc, stdout, stderr, since=None):
    """Pass rule of one sweep check.

    df2-n1-refused: the server must refuse the launch, so rc != 0 and the refusal message is present. The engine
    prints it to the server log, not to this driver's output: vl_video_cache.main prints `SERVER_LOG <path>` right
    after the server starts (vl_video_cache.py, `print(f"SERVER_LOG ...`), so that file is searched too.
    """
    if name == "df2-n1-refused":
        if rc == 0:
            return False
        text = stdout + stderr
        m = re.search(r"^SERVER_LOG (.+)$", stdout, re.M)
        lg = Path(m.group(1).strip()) if m else None
        # only a log written by this run: an earlier run may have left the same file name behind
        if lg and lg.is_file() and (since is None or lg.stat().st_mtime >= since):
            text += lg.read_text(encoding="utf-8", errors="replace")
        return Q36_REFUSAL in text
    if rc != 0 or "VLC PASS" not in stdout:
        return False
    return name != "mtp-video" or bool(Q36_MTPLEG.search(stdout))


def q36_models(model_dir=Q36_DIR):
    """(gguf, mmproj, draft) under the Qwen3.6 model directory; a missing file is Inconclusive (exit 75)."""
    d = Path(model_dir)

    def find(pats, skip=()):
        for pat in pats:
            for f in sorted(glob.glob(str(d / "**" / pat), recursive=True)):
                b = os.path.basename(f)
                if not _LATER_SHARD.search(b) and not any(k in b.lower() for k in skip):
                    return f
        return None
    found = {"gguf": find(["*Q4_K_M*.gguf", "*.gguf"], skip=("mmproj", "dflash", "mtp")),
             "mmproj": find(["*mmproj*.gguf"]),
             "draft": find(["*dflash*.gguf", "*DFlash*.gguf"])}
    miss = [k for k, v in found.items() if not v]
    if miss:
        raise Inconclusive(f"q36-weights-missing {','.join(miss)} in {d}")
    return found["gguf"], found["mmproj"], found["draft"]


def q36_checks(exe, gguf, mmproj, draft, fixtures, out):
    """[(name, argv, extra_env)] of the sweep: image, canary+radix video, MTP video on the embedded head, DFlash2 refusal at one slot."""
    base = [sys.executable, str(HERE / "vl_video_cache.py"), "--exe", exe, "--gguf", gguf, "--mmproj", mmproj,
            "--fixtures", fixtures]
    return [("image", base + ["--legs", "image", "--out", str(out / "q36-image")], {}),
            ("video-radix", base + ["--legs", "canary,radix", "--out", str(out / "q36-video")], {}),
            ("mtp-video", base + ["--legs", "mtpvid", "--mtp-embedded", "--out", str(out / "q36-mtpvid")], {}),
            ("df2-n1-refused", base + ["--legs", "image", "--out", str(out / "q36-df2")],
             {"LAIATH_ME_EXTRA_ARGV": f"--dflash2-draft {draft}"})]


def run_q36_sweep(a, out):
    """Existing Qwen3.6 vision checks as subprocesses (each bounded by Q36_TIMEOUT_S); returns the exit code."""
    fixtures = os.environ.get(Q36_FIXTURES_ENV, "")
    if not fixtures or not Path(fixtures).is_dir():
        raise Inconclusive(f"q36-fixtures-missing set {Q36_FIXTURES_ENV} to a video fixture directory")
    gguf, mmproj, draft = q36_models()
    results = {}
    for name, argv, extra in q36_checks(a.exe, gguf, mmproj, draft, fixtures, Path(a.out)):
        env = dict(os.environ)
        env.pop("LAIATH_ME_EXTRA_ARGV", None)
        env.update(extra)
        log = Path(a.out) / f"q36-{name}.log"
        started = time.time() - 2.0
        try:
            p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=Q36_TIMEOUT_S)
            text = p.stdout + p.stderr
            log.write_text(text, encoding="utf-8")
            results[name] = q36_verdict(name, p.returncode, p.stdout, p.stderr, started)
            if p.returncode == EXIT_INCONCLUSIVE and not results[name] and name != "df2-n1-refused":
                raise Inconclusive(f"q36-{name}-inconclusive see {log}")
        except subprocess.TimeoutExpired as e:
            partial = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            log.write_text(f"timeout after {Q36_TIMEOUT_S} s\n{partial}", encoding="utf-8")
            results[name] = name == "df2-n1-refused" and q36_verdict(name, 1, partial, "")
        print(f"Q4V Q36-CHECK {name} ok={int(results[name])} log={log}", flush=True)
    passed = sum(results.values())
    failed = len(results) - passed
    print(f"Q4V Q36-SWEEP checks={len(results)} passed={passed} failed={failed} "
          f"has_df2_refusal={int(results.get('df2-n1-refused', False))} has_mtp_video={int(results.get('mtp-video', False))}", flush=True)
    return 0 if failed == 0 else 1


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, choices=LEGS)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gguf", default="auto")
    ap.add_argument("--mmproj", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mc", type=int, default=None, help="--max-concurrent of the parametrised legs")
    ap.add_argument("--max-ctx", type=int, default=None, help="--max-ctx of the parametrised legs (default 4096)")
    ap.add_argument("--kinds", default="text,image,video", help="comma list of text,image,video,order,image-logprobs")
    ap.add_argument("--n-prompts", type=int, default=3, help="prompts per kind of the speculative legs (1..3)")
    ap.add_argument("--frames", default=None, help="video frame counts, comma list (old legs 4, new legs 8)")
    ap.add_argument("--accept-floor-ratio", type=float, default=0.5, help="accept rate floor as a ratio of the text rate")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    srv = x = None
    if a.mc is None and a.leg in ("batch", "mtp-batch", "mtp-batch-mix", "dflash2-multislot"):
        a.mc = 2  # the smallest concurrent point
    new_leg = a.leg in NEW_LEGS
    try:
        if a.leg == "q36-sweep":
            return run_q36_sweep(a, out)
        df2 = a.leg == "dflash2" or a.leg in DF2_NEW_LEGS
        gguf, mmproj, draft = resolve_models(a.gguf, a.mmproj, "auto" if df2 else None)
        if df2 and not draft:
            raise Inconclusive(f"dflash2-draft-not-found-in-{MODEL_DIR}")
        if a.leg in ("mtp", "dflash2") + REF_LEGS and not (a.leg == "mtp-batch-mix" and (a.max_ctx or DEFAULT_CTX) != DEFAULT_CTX):
            load_ref(out)  # fail before the server starts
        if a.frames is None:
            a.frames = "8" if new_leg else "4"
        a.free_mb = free_mb()
        max_frames = max(parse_frames(a.frames) + [4])
        fx_dir = out / "fixtures"
        make_fixtures.write_fixtures(str(fx_dir))
        make_fixtures.write_q4v_fixtures(str(fx_dir), max_frames if new_leg else make_fixtures.VIDEO_FRAMES)
        allow = ((DF2_HEADROOM_ENV, DF2_STATS_ENV) if a.leg in DF2_NEW_LEGS else (DF2_HEADROOM_ENV,)) if df2 else ()
        env = me_client.strip_env(os.environ, allow=allow)
        if df2:
            env[DF2_HEADROOM_ENV] = "1024"
        if a.leg in DF2_NEW_LEGS:
            env[DF2_STATS_ENV] = "1"
        if lowmem_leg(a.leg, a.max_ctx):
            env[LOWMEM_CUSHION_ENV] = "1"
        srv = me_client.Server(a.exe, gguf, server_argv(a.leg, mmproj, draft, a.mc, a.max_ctx), env, out / a.leg)
        srv.start()
        if not srv.wait_ready():
            raise Inconclusive(f"server-not-ready {mem_terms(a)}")
        x = Ctx(srv, fx_dir)
        x.opts = a
        LEG_FN[a.leg](x, out)
    except Inconclusive as e:
        print(f"Q4V {a.leg} FAIL inconclusive={e} {mem_terms(a)}", flush=True)
        return EXIT_INCONCLUSIVE
    except DriverError as e:
        print(f"Q4V {a.leg} FAIL driver: {e}", flush=True)
        return 1
    except ValueError as e:
        print(f"Q4V {a.leg} FAIL args: {e}", flush=True)
        return 2
    except (RuntimeError, OSError) as e:
        print(f"Q4V {a.leg} FAIL inconclusive=server-start {e} {mem_terms(a)}", flush=True)
        return EXIT_INCONCLUSIVE
    finally:
        if srv is not None and srv.proc is not None:
            srv.stop()
    if x.failed:
        print(f"Q4V {a.leg} FAIL {','.join(x.failed)}", flush=True)
        return 1
    print(f"Q4V {a.leg} PASS", flush=True)
    return 0


def mem_terms(a):
    """free_mb and the formula terms (page size 64, context, slots) of a memory-bound start or refusal."""
    return f"free_mb={fmt_free(getattr(a, 'free_mb', None))} page_size=64 max_ctx={a.max_ctx or DEFAULT_CTX} mc={a.mc or 1}"


if __name__ == "__main__":
    sys.exit(main())
