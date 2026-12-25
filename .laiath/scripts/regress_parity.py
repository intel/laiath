# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Shared regression-parity driver for the pr-review pipeline (harness-owned; plan.md section 6).
#
# Existing entry considered: perf_vs_base.py (numeric ratios only, no token digests), rejected for that
# reason: parity needs the greedy output itself. This driver never decides parity: it prints digests and
# text checks; the head-vs-base compare is review_score.py's, reading the head and the at-base logs
# (validation_status.py hands no base data to a non-perf driver, validation_status.py:7369, :7380-7382).
#
# Run from the tree under test (cwd = the tree root: its laiath-api is served); this file and
# workloads/perf-sweep/prompts.json are read from the driver's own trusted root (Path(__file__).parents[2]),
# never from the PR tree. Stdlib + perf_vs_base helpers only; argv lists only; stops only its own server child.
#
# Role from $LAIATH_VALIDATION_ROLE: `base` runs each prompt twice and prints
#   PARITY_BASE <pid> run=<1|2> digest=<sha256> kind=<bytes|text>
#   PARITY_BASE_DIVERGE <pid> pos=<n|none>
# anything else is `head`: one run per prompt, prints
#   PARITY_HEAD <pid> digest=<sha256> kind=<bytes|text>
#   PARITY_TEXT <pid> leak=<0|1> rep=<0|1>
#   REACH_OK <key>   only for a `counter` REGISTRY entry whose obs source was observed (REACH_OK is printed from the
#       counter branch only)
#   REACH_STATIC <key> via=<obs>   a `static` entry whose obs source holds and >= 1 request was served
#   REACH_EXERCISED <key> via=<stim>   an `exercised` entry whose stimulus answered 2xx (never REACH_OK)
#   REACH_UNFORCED <key> needs=<flag>   a force flag is missing from the launched argv (no REACH_OK then)
#   REACH_UNTRACEABLE <key> [kind=gap|offline]   key not in REGISTRY, or a gap/offline entry (review_score: UNRUN)
# REGISTRY obs grammar: a source = terms joined by `&` (all must hold; feat: terms must hold on ONE request); a key
# is observed when ANY source holds. Terms: feat:<field>[>=N|<=N|=V|!=V|?] (default `> 0`; bool True = 1; null never
# satisfies a numeric rule), stats:<a.b>[+<c.d>] (/v1/stats, summed paths, delta), metric:<name|prefix*>[+<name>]
# (/v1/metrics, sum over label sets, delta; `metric:*` = any sample present), log:<regex> (match count in the server
# log), gguf:<key>=V|!=V (GGUF header metadata), argv:<flag>=<value prefix> (launched argv).
# `--list-keys` prints REGISTRY as JSON (no server, no build).
# Both roles print FAIL_ITEM <pid> per prompt whose text check (or request) failed (failure signature,
# plan.md RT-S2) and exit 1 then. Every request prints PARITY_PROMPT_TOKENS <pid> served=<n>; a served
# usage.prompt_tokens that is not a positive int, or that differs between base run 1 and run 2 of one prompt, is
# a driver error (exit 75 = INCONCLUSIVE), not a parity result (RT-15). target_tokens is a size label and is
# not compared (a head-vs-base served-count check is not implemented; the digest comparison covers it). `<arch>:ar` is REACH_OK only when one head request was plain AR (RA-4).
# Stimuli (both roles, after the prompt loop, only when a requested key's REGISTRY `stim` lists one): repeat,
# concurrent, grammar, hint, image (needs --mmproj), session. Each prints the prompt grammar under pid `stim-<name>`
# (base twice, head once; rep is always 0: structured output); a failed request prints
# `PARITY_REQUEST_FAILED stim-<name> <err>` and FAIL_ITEM stim-<name>.
# Before the server starts it prints `SERVER_ARGV <shlex-quoted server args>` (the argv after the server binary,
# one line per run) and `PARITY_SERVER_LOG <path>` (the server's stdout+stderr file).
#
# Injection (tests only): LAIATH_PERF_SERVER_BIN as in perf_vs_base.py (argv prefix, JSON array or one
# word); when set the cargo build is skipped. Unset = shipping path (build, then the built laiath-api).
import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
TRUSTED_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.secure_url import require_secure_url, secure_opener  # noqa: E402  (trusted sibling)
import gguf_header  # noqa: E402  (trusted sibling)
import perf_vs_base as pvb  # noqa: E402  (trusted sibling)

API_SRC = "laiath/crates/laiath-api/src/"
ENGINE_RS = API_SRC + "engine.rs"
METRICS_RS = API_SRC + "handlers/metrics.rs"
STATE_RS = "laiath/crates/laiath-engine/src/state.rs"
DROPKV_RS = "laiath/crates/laiath-engine-base/src/model/dropkv_round.rs"
DFLASH_RS = "laiath/crates/laiath-engine-base/src/spec_decode/dflash.rs"
DFLASH2_RS = "laiath/crates/laiath-engine-base/src/spec_decode/dflash2.rs"
CPU_EXPERT_RS = "laiath/crates/laiath-engine-base/src/model/cpu_expert.rs"
DSPARK_RS = "laiath/crates/laiath-engine-base/src/spec_decode/dspark.rs"


def _entry(kind, obs=(), argv=(), env=(), stim=(), anchor=(), why=""):
    return {"kind": kind, "obs": list(obs), "force": {"argv": list(argv), "env": list(env)}, "stim": list(stim),
            "anchor": list(anchor), "why": why}


# Key -> how to observe that its path ran (plan.md D4 registry table; WP3b adds the remaining feature ids).
# Parts (`<Arch>:<part>`) are keyed by the part; features by `feature:<id>`. `anchor` = the repo files that hold each
# feat:/metric:/stats:/log: literal.
REGISTRY = {
    "ar": _entry("counter", ["feat:prefill_chunk_count"], anchor=[ENGINE_RS], why="plain AR request (ar_seen rule)"),
    "spec_solo": _entry("counter", ["feat:m5_mtp_drafted"], argv=["--mtp-gguf"], anchor=[ENGINE_RS]),
    "cb_ar": _entry("counter", ["feat:m3_batched_decode_steps"], argv=["--max-concurrent>=2"],
                    stim=["concurrent"], anchor=[ENGINE_RS]),
    "cb_spec": _entry("counter", ["feat:m3_batched_draft_steps"], argv=["--max-concurrent>=2", "--mtp-gguf"],
                      stim=["concurrent"], anchor=[ENGINE_RS]),
    "feature:radix-attention": _entry(
        "counter", ["feat:m2_radix_hit", "feat:m2_radix_matched_tokens",
                    "stats:radix_cache.prefix_match_hits+radix_cache.prefix_match_partial"],
        stim=["repeat"], anchor=[ENGINE_RS, METRICS_RS]),
    "feature:xgrammar-integration": _entry(
        "counter", ["feat:m6_grammar_active", "feat:m6_grammar_constrained"], stim=["grammar"], anchor=[ENGINE_RS]),
    "feature:mtp-speculative-decoding": _entry("counter", ["feat:m5_mtp_drafted"], argv=["--mtp-gguf"],
                                               anchor=[ENGINE_RS]),
    "feature:continuous-batching": _entry("counter", ["feat:m3_batched_decode_steps"],
                                          argv=["--max-concurrent>=2"], stim=["concurrent"], anchor=[ENGINE_RS]),
    "feature:quant-q4-k-m": _entry("static", ["gguf:general.file_type=15"], why="GGUF general.file_type 15 (Q4_K_M)"),
    "feature:quant-q5-k-m": _entry("static", ["gguf:general.file_type=17"], why="GGUF general.file_type 17 (Q5_K_M)"),
    "feature:quant-q8-0": _entry("static", ["gguf:general.file_type=7"], why="GGUF general.file_type 7 (Q8_0)"),
    "feature:turboquant": _entry("static", ["argv:--kv-cache-dtype=turboquant"], argv=["--kv-cache-dtype"],
                                 why="launched --kv-cache-dtype starts with turboquant"),
    "feature:prometheus-metrics": _entry("counter", ["metric:*"], anchor=[METRICS_RS],
                                         why="GET /v1/metrics answers with >= 1 sample"),
    "feature:session-management-api": _entry("exercised", stim=["session"],
                                             why="session verbs answered (stimulus set by WP4)"),
    "feature:moe-expert-loading": _entry("counter", ["metric:laiath_expert_cache_hits_total"], anchor=[METRICS_RS]),
    "feature:dropkv-kv-eviction": _entry(
        "counter", ["log:DROPKV_ROUND |DROPKV_EVICT "], argv=["--dropkv-budget"], anchor=[DROPKV_RS]),
    "feature:chunked-prefill": _entry("counter", ["feat:prefill_chunk_count>=2"], argv=["--prefill-chunk-size"],
                                      anchor=[ENGINE_RS], why="a prompt prefilled in more than one chunk"),
    "feature:tokendance-multi-agent-kv-sharing": _entry(
        "counter", ["metric:laiath_prefix_cache_hits_total", "metric:laiath_prefix_cache_partial_total"],
        argv=["--radix-midflight-share", "--max-concurrent>=2"], stim=["concurrent"], anchor=[METRICS_RS]),
    "feature:cascade-attention": _entry(
        "counter", [r"log:\[DRAFT_CASCADE\] n=\d+ cascade_enabled=true"], env=["LAIATH_CASCADE_DIAG"],
        argv=["--mtp-gguf", "--max-concurrent>=2"], stim=["concurrent"], anchor=[STATE_RS],
        why="the marker is an eprintln! printed only under LAIATH_CASCADE_DIAG inside step_spec_draft_batched "
            "(state.rs), the batched MTP draft path; cascade_enabled=false is idle"),
    "feature:gdn-snapshot-retention-policy": _entry(
        "counter", ["feat:m1_state_tier>=4 & feat:gdn_snapshot_policy_src!=server_default & "
                    "gguf:general.architecture!=gemma4"],
        argv=[], stim=["policy"], anchor=[ENGINE_RS],
        why="a GDN snapshot restored under a request- or topology-chosen policy; the per-request "
            "execution_plan.workload.evict_policy route (execution_plan.rs:158-171) is the stimulus; "
            "--gdn-snapshot-policy sets the server default (laiath-api.rs:587-591), which is idle "
            "(server_default is a config echo, engine.rs:214-220)"),
    "feature:gdn-hybrid": _entry("static", ["feat:mem_gdn_state_mb"], anchor=[ENGINE_RS],
                                 why="mem_gdn_state_mb > 0 is a model constant (engine.rs:166), a request was served"),
    "feature:swa-ring-radix-interaction": _entry(
        "counter", ["feat:m1_state_tier>=4 & gguf:general.architecture=gemma4"], stim=["repeat"], anchor=[ENGINE_RS],
        why="m1_state_tier is the GDN snapshot OR the Gemma4 SWA window (engine.rs:96-97): arch guard picks SWA"),
    "feature:radix-nvme-offload": _entry(
        "counter", ["stats:offload_stats.spills+offload_stats.restores_ok"], argv=["--nvme-offload-dir"],
        stim=["repeat"], anchor=[METRICS_RS]),
    "feature:hierarchical-kv": _entry("counter", ["feat:m1_hit_tier>=5"], argv=["--nvme-offload-dir"],
                                      stim=["repeat"], anchor=[ENGINE_RS], why="reuse served from host RAM / NVMe"),
    "feature:tiered-kv": _entry("counter", ["feat:m1_hit_tier>=5"], stim=["repeat"], anchor=[ENGINE_RS],
                                why="reuse served from host RAM (5) / NVMe (6), engine.rs:93-95"),
    "feature:gemma4-mtp-speculative-decoding": _entry(
        "counter", ["feat:m5_mtp_drafted & gguf:general.architecture=gemma4"], argv=["--mtp-gguf"],
        anchor=[ENGINE_RS], why="MTP drafted on a gemma4 GGUF (arch guard)"),
    "feature:dflash-speculative-decoding": _entry(
        "counter", [r"log:\[dflash2?\] (round|done)"], argv=["--dflash2-draft"],
        anchor=[DFLASH_RS, DFLASH2_RS]),
    "feature:kv-lifecycle-placement-hints": _entry(
        "counter", ["feat:hint_tier_applied<=3"], stim=["hint"], anchor=[ENGINE_RS],
        why="255 = no hint (engine.rs:222-223); only an applied tier 0..=3 counts"),
    "feature:qwen3vl-vision-support": _entry(
        "counter", ["metric:vit_cache_hit_total+vit_cache_miss_total"], argv=["--mmproj"], stim=["image"],
        anchor=[METRICS_RS], why="vision-encoder cache counters have no laiath_ prefix (metrics.rs:938-944)"),
    "feature:moe-expert-ssd-offload": _entry(
        "counter", ["feat:ssd_expert_hits", "feat:ssd_expert_misses"], argv=["--ssd-moe-enable"], anchor=[ENGINE_RS]),
    "feature:smoe-cpu-expert-compute": _entry(
        "counter", [r"log:\[moe_cpu\] stats .*experts_cpu=[1-9]"], argv=["--moe-cpu-experts"],
        anchor=[CPU_EXPERT_RS], why="the init line also prints when off; only a stats line with experts_cpu >= 1 counts"),
    "feature:dgpu-smoe-3tier-table-mode": _entry(
        "counter", ["metric:laiath_moe_offload_prefetch_*"], argv=["--moe-prefetch", "--ssd-moe-enable"],
        anchor=[METRICS_RS]),
    "feature:prompt-reuse-tokenize-table": _entry(
        "counter", ["feat:tokenize_reused_tokens"], argv=["--tokenize-reuse"], stim=["repeat"], anchor=[ENGINE_RS],
        why="server flag --tokenize-reuse / env LAIATH_TOKENIZE_REUSE turns it on; off by default "
            "(laiath-api.rs:290-294)"),
    "feature:dspark-speculative-decoding": _entry(
        "counter", [r"log:\[dspark\] (round|done)"], argv=["--dspark-draft"], anchor=[DSPARK_RS],
        why="unconditional eprintln! markers of the DSpark round loop (dspark.rs); needs a --dspark-draft launch"),
    "feature:minicpm5-moe": _entry("static", ["gguf:general.architecture=minicpm5"],
                                   why="GGUF general.architecture minicpm5 (arch_dispatch.rs:34)"),
    "feature:multi-lora": _entry(
        "gap", why="no field, stats key or metric in laiath-api (grep lora over laiath/crates/laiath-api/src)"),
    "feature:sparse-attention": _entry(
        "gap", why="no field, stats key or metric in laiath-api (grep sparse_attn|sparse-attn|sparse_attention over "
                   "laiath/crates/laiath-api/src)"),
    "feature:priority-scheduling": _entry(
        "gap", why="ChatCompletionRequest has no priority field (schema.rs:48-142); scheduler.md:135: no priority "
                   "ordering; registry row is claimed proposed"),
    "feature:test-metadata-registry": _entry("offline", why="not a server path"),
}
# feature-registry.yaml ids that have NO REGISTRY row because no parity observable exists (no feat: field, metric,
# stats key or eprintln! marker the driver could read, and no stimulus that reaches the feature): id -> reason.
# `--list-keys` lists REGISTRY + ALIASES, i.e. (registry ids - EXEMPT) + aliases + parts; the test derives its
# expected count the same way and checks every exempt id exists in feature-registry.yaml.
EXEMPT = {
    "quant-q3-k": "no GGUF general.file_type is named for Q3_K in the spec or evidence; no counter",
    "native-decisions-api": "POST /v1/decisions is no chat request; its markers are tracing lines only",
    "logprobs": "request-level option; proposed, no code ref, metric or log marker to read",
    "thinking-budget": "request-level option; proposed, no code ref, metric or log marker to read",
    "tool-call-render-parse": "template render and parse; proposed, no counter, metric or log marker",
    "sse-streaming": "stream framing of the HTTP reply; proposed, no counter, metric or log marker",
    "prompt-offset-gdn-pin-hint": "markers are tracing lines only (no eprintln!) and no stimulus sends the hint",
    "completions-endpoint": "/v1/completions route; the driver has no stimulus that calls it",
}
ALIASES = {"feature:radix": "feature:radix-attention", "feature:mtp": "feature:mtp-speculative-decoding",
           "feature:grammar": "feature:xgrammar-integration"}
STIMULI = ("repeat", "concurrent", "grammar", "hint", "policy", "image", "session")  # run order, after the prompt loop
LEAK_MARKERS = ("<|channel>", "<channel|>", "<|turn>", "<turn|>", "<eos>")
DEFAULT_KEYS = ["1K", "2K"]
DEFAULT_MAX_NEW = 64
# validation_status.py:141 DRIVER_INCONCLUSIVE_EXIT (recorded INCONCLUSIVE at :7538-7540): a driver error is
# never a FAIL record (review_score would read head FAIL + base PASS as REGRESSED, review_score.py:219-224)
DRIVER_INCONCLUSIVE_EXIT = 75
REQUEST_TIMEOUT_S = 900  # basis: a 2K prefill + 64 decode tokens on the slowest box is minutes; backstop only


def resolve_key(key):
    """REGISTRY entry of a reach key (alias applied; `<Arch>:<part>` by the part after the last `:`) or None."""
    key = ALIASES.get(key, key)
    if key.startswith("feature:"):
        return REGISTRY.get(key)
    return REGISTRY.get(key.rsplit(":", 1)[-1])


def _split_op(body):
    """'a>=4' -> ('a', '>=', '4'); 'a?' -> ('a', '?', ''); 'a' -> ('a', '', '')."""
    if body[-1:] == "?":
        return body[:-1].strip(), "?", ""
    for op in ("!=", ">=", "<=", "="):
        if op in body:
            name, val = body.split(op, 1)
            return name.strip(), op, val.strip()
    return body.strip(), "", ""


def _num(v):
    """bool -> 1/0, int/float -> itself, anything else (incl. None) -> None."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return v
    return None


def _val_num(val):
    try:
        return float(val)
    except ValueError:
        return {"true": 1.0, "false": 0.0}.get(val.lower())


def _feat_ok(feats, name, op, val):
    """One feat: term on one request's features; null/absent never satisfies any rule."""
    v = feats.get(name)
    if v is None:
        return False
    if op == "?":
        return True
    n, want = _num(v), _val_num(val)
    if op == "":
        return n is not None and n > 0
    if op in ("=", "!="):
        eq = (n == want) if (n is not None and want is not None) else str(v).lower() == val.lower()
        return eq if op == "=" else not eq
    if n is None or want is None:
        return False
    return n >= want if op == ">=" else n <= want


def _json_path_sum(obj, spec):
    """Sum of the numeric values at each `a.b` path of `spec` (`a.b+c.d`); a missing path counts 0."""
    total = 0.0
    for path in spec.split("+"):
        cur = obj
        for part in path.strip().split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        n = _num(cur)
        total += n if n is not None else 0
    return total


def metric_samples(text):
    """[(name, value)] of a Prometheus text body: every label set is its own sample."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        head, _, val = line.rpartition(" ")
        try:
            out.append((head.split("{", 1)[0].strip(), float(val)))
        except ValueError:
            pass
    return out


def _metric_sum(text, spec):
    """Sum over every label set of the samples named by `spec` (`name|prefix*`, joined by `+`); None without text."""
    if text is None:
        return None
    total = 0.0
    for name, val in metric_samples(text):
        for pat in spec.split("+"):
            pat = pat.strip()
            if pat.endswith("*") and name.startswith(pat[:-1]) or name == pat:
                total += val
                break
    return total


def _argv_value(argv, flag):
    """(found, value|None) of `flag` in the launched argv (`--flag value` or `--flag=value`)."""
    for i, a in enumerate(argv):
        if a == flag:
            return True, (argv[i + 1] if i + 1 < len(argv) else None)
        if a.startswith(flag + "="):
            return True, a[len(flag) + 1:]
    return False, None


def _unforced(ent, argv):
    """The first force.argv entry the launched argv does not satisfy, or None."""
    for f in ent["force"]["argv"]:
        flag, op, val = _split_op(f)
        found, got = _argv_value(argv, flag)
        if not found:
            return f
        if op == ">=":
            n, want = _val_num(got or ""), _val_num(val)
            if n is None or want is None or n < want:
                return f
    return None


def _term_holds(term, ctx):
    """A non-feat term against the run context `ctx` (stats/metrics (before, after), log text, gguf meta, argv)."""
    kind, _, body = term.partition(":")
    if kind == "stats":
        before, after = ctx.get("stats", (None, None))
        return before is not None and after is not None \
            and _json_path_sum(after, body) - _json_path_sum(before, body) > 0
    if kind == "metric":
        before, after = ctx.get("metrics", (None, None))
        if body.strip() == "*":
            return after is not None and len(metric_samples(after)) > 0
        got = _metric_sum(after, body)
        return before is not None and got is not None and got - _metric_sum(before, body) > 0
    if kind == "log":
        try:
            return len(re.findall(body, ctx.get("log") or "")) > 0
        except re.error:
            return False
    if kind == "gguf":
        key, op, val = _split_op(body)
        meta = ctx.get("meta")
        if not isinstance(meta, dict) or key not in meta or op not in ("=", "!="):
            return False
        eq = str(meta[key]) == val
        return eq if op == "=" else not eq
    if kind == "argv":
        flag, op, val = _split_op(body)
        found, got = _argv_value(ctx.get("argv") or [], flag)
        return found and op == "=" and got is not None and got.startswith(val)
    return False


def source_holds(src, ctx):
    """One obs source: its feat: terms must hold together on ONE request, every other term on the run."""
    terms = [src] if src.startswith("log:") else [t.strip() for t in src.split("&")]
    feat_terms = [_split_op(t[len("feat:"):]) for t in terms if t.startswith("feat:")]
    if feat_terms and not any(all(_feat_ok(f, n, o, v) for n, o, v in feat_terms) for f in ctx.get("reqs", [])):
        return False
    return all(_term_holds(t, ctx) for t in terms if not t.startswith("feat:"))


def _fetch(url):
    """(body text|None): an unreachable or failing endpoint is a source not observed, never a crash."""
    try:
        with secure_opener().open(require_secure_url(url), timeout=30) as r:
            return r.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return None


def _fetch_json(url):
    text = _fetch(url)
    try:
        return json.loads(text) if text is not None else None
    except ValueError:
        return None


def load_policy(path):
    keys, max_new = list(DEFAULT_KEYS), DEFAULT_MAX_NEW
    tun = {"rep_ngram": 3, "rep_min": 4}
    try:
        par = json.loads(Path(path).read_text(encoding="utf-8")).get("parity", {})
        for name in ("rep_ngram", "rep_min"):
            if isinstance(par.get(name), int) and not isinstance(par[name], bool) and par[name] > 0:
                tun[name] = par[name]
        if isinstance(par.get("prompt_keys"), list) and par["prompt_keys"]:
            keys = [str(k) for k in par["prompt_keys"]]
        if isinstance(par.get("max_new_tokens"), int) and par["max_new_tokens"] > 0:
            max_new = par["max_new_tokens"]
    except (OSError, ValueError, AttributeError):
        pass
    return keys, max_new, tun


def text_checks(text, ngram=3, rep_min=4):
    """(leak, rep): control-marker leak; any word `ngram`-gram repeated `rep_min`+ times."""
    leak = int(any(m in text for m in LEAK_MARKERS))
    w = text.split()
    counts = {}
    for i in range(len(w) - ngram + 1):
        g = tuple(w[i:i + ngram])
        counts[g] = counts.get(g, 0) + 1
    return leak, int(any(c >= rep_min for c in counts.values()))


def extract(resp):
    """(text, token_chunks|None, features, prompt_tokens, completion_tokens) from a chat-completions body."""
    ch = (resp.get("choices") or [{}])[0]
    text = (ch.get("message") or {}).get("content") or ""
    chunks = None
    lp = ch.get("logprobs") or {}
    content = lp.get("content") if isinstance(lp, dict) else None
    if isinstance(content, list) and content:
        chunks = []
        for c in content:
            b = c.get("bytes")
            chunks.append(bytes(b) if isinstance(b, list) else str(c.get("token", "")).encode("utf-8"))
    feats = (resp.get("laiath_metrics") or {}).get("features") or {}
    usage = resp.get("usage") or {}
    return text, chunks, feats, usage.get("prompt_tokens"), usage.get("completion_tokens")


def digest(text, chunks):
    """(sha256 hex, kind): per-token bytes when served, else the completion text."""
    if chunks:
        return hashlib.sha256(b"".join(chunks)).hexdigest(), "bytes"
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), "text"


def diverge_pos(a, b):
    """First differing token index (bytes kind) or char index (text kind); None when equal."""
    (ta, ca), (tb, cb) = a, b
    sa, sb = (ca, cb) if (ca and cb) else (ta, tb)
    for i in range(min(len(sa), len(sb))):
        if sa[i] != sb[i]:
            return i
    return None if len(sa) == len(sb) else min(len(sa), len(sb))


def post_chat(base_url, model, prompt, max_new, logprobs=True, extra=None, content=None):
    """`extra` = body fields added to the chat request; `content` replaces messages[0].content (image parts)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt if content is None else content}],
            "temperature": 0, "max_tokens": max_new, "stream": False, "thinking": False, **(extra or {})}
    if logprobs:
        body["logprobs"] = True
    req = urllib.request.Request(require_secure_url(base_url + "/v1/chat/completions"), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with secure_opener().open(req, timeout=REQUEST_TIMEOUT_S) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        if logprobs and e.code == 400:
            return post_chat(base_url, model, prompt, max_new, logprobs=False, extra=extra, content=content)
        raise


def post_json(url, body):
    """(http status, parsed JSON dict or {}) of one POST; an HTTP error status is returned, never raised."""
    req = urllib.request.Request(require_secure_url(url), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with secure_opener().open(req, timeout=REQUEST_TIMEOUT_S) as r:
            code, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read()
    try:
        obj = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        obj = {}
    return code, obj if isinstance(obj, dict) else {}


def _png_data_url():
    """A 4x4 RGB PNG built in memory (no file) as a data: URL (schema.rs image_url part)."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    rows = b"".join(b"\x00" + bytes([40 * i, 90, 200]) * 4 for i in range(4))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def served_model(base_url):
    try:
        with secure_opener().open(require_secure_url(base_url + "/v1/models"), timeout=30) as r:
            return json.loads(r.read().decode())["data"][0]["id"]
    except (OSError, ValueError, KeyError, IndexError):
        return "default"


def wait_ready(base_url, proc, timeout):
    """True when /ready answers 200; False when the server exits first or `timeout` s elapse."""
    end = time.time() + timeout
    while proc.poll() is None and time.time() < end:
        try:
            with secure_opener().open(require_secure_url(base_url + "/ready"), timeout=5) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def cb_concurrent(base_url, model, prompt, max_new, n=2):
    """n concurrent identical requests (a batched path only runs with >= 2 sessions); the extract() tuples of the
    ones that answered."""
    out = [None] * n

    def one(i):
        try:
            out[i] = extract(post_chat(base_url, model, prompt, max_new))
        except (OSError, ValueError):
            out[i] = None
    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()  # bounded: each thread ends by its request timeout
    return [o for o in out if o]


def run_stim(name, base_url, model, prompt, max_new):
    """One stimulus request set -> (text, chunks, [features per answered request]); OSError / ValueError = the
    stimulus failed (the message names what failed)."""
    if name == "concurrent":
        got = cb_concurrent(base_url, model, prompt, max_new)
        if not got:
            raise ValueError("no concurrent request answered")
        return got[0][0], got[0][1], [g[2] for g in got]
    if name == "session":
        # the handle is server-issued by open_session (cache_session.rs), never client-chosen
        verb_url = base_url + "/v1/admin/cache/"
        code, obj = post_json(verb_url + "open_session", {"priority": 1})
        handle = str(obj.get("handle") or "")
        if not 200 <= code < 300 or not handle:
            raise ValueError(f"open_session {code}")
        text, chunks, feats = extract(post_chat(base_url, model, prompt, max_new,
                                                extra={"extras": {"engine.cache_session": handle}}))[:3]
        for verb, extra in (("set_priority", {"priority": 2}), ("release", {})):
            code = post_json(verb_url + verb, {"handle": handle, **extra})[0]
            if not 200 <= code < 300:
                raise ValueError(f"{verb} {code}")
        return text, chunks, [feats]
    extra, content = None, None
    if name == "grammar":
        extra = {"response_format": {"type": "json_schema", "json_schema": {"name": "regress_parity", "schema": {
            "type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}}}
    elif name == "hint":
        extra = {"execution_plan": {"plan_id": "regress-parity-hint", "placement_hints": [
            {"action": "pin", "priority": 2, "share_scope": "SESSION"}]}}
    elif name == "policy":
        extra = {"execution_plan": {"workload": {"evict_policy": "LRU"}}}
    elif name == "image":
        content = [{"type": "text", "text": "Describe the image."},
                   {"type": "image_url", "image_url": {"url": _png_data_url()}}]
    text, chunks, feats = extract(post_chat(base_url, model, prompt, max_new, extra=extra, content=content))[:3]
    return text, chunks, [feats]


def is_ar_request(feats, ctok):
    """RA-4 (plan.md:486): a plain AR request: prefill ran, no batched/draft step, tokens were generated.
    Wire: FeatureTrace u32 fields are always serialized; m5_mtp_drafted is Option<u32>, null when MTP is off
    (engine.rs:126, handler.rs:761). An absent field is no AR evidence (fail closed)."""
    def num(k):
        v = feats.get(k)
        return v if isinstance(v, int) and not isinstance(v, bool) else None
    if not (isinstance(ctok, int) and not isinstance(ctok, bool) and ctok > 0):
        return False
    pre = num("prefill_chunk_count")
    if pre is None or pre <= 0:
        return False
    if num("m3_batched_decode_steps") != 0 or num("m3_batched_draft_steps") != 0:
        return False
    return "m5_mtp_drafted" in feats and (feats["m5_mtp_drafted"] is None or num("m5_mtp_drafted") == 0)


def _read_meta(gguf):
    """GGUF header metadata dict, or None when the file is not a readable GGUF (a gguf: term is then false)."""
    try:
        return gguf_header.read_header(gguf)["metadata"]
    except (OSError, ValueError, KeyError):
        return None


def _print_runs(role, pid, runs, leak, rep):
    """The digest and text-check lines of one prompt or stimulus (`runs` = [(text, chunks)])."""
    if role == "base":
        for i, (text, chunks) in enumerate(runs, 1):
            d, kind = digest(text, chunks)
            print(f"PARITY_BASE {pid} run={i} digest={d} kind={kind}", flush=True)
        pos = diverge_pos(runs[0], runs[1])
        print(f"PARITY_BASE_DIVERGE {pid} pos={'none' if pos is None else pos}", flush=True)
    else:
        d, kind = digest(*runs[0])
        print(f"PARITY_HEAD {pid} digest={d} kind={kind}", flush=True)
        print(f"PARITY_TEXT {pid} leak={leak} rep={rep}", flush=True)


def _miss(key, kind, misses):
    print(f"REACH_MISS {key} kind={kind}", flush=True)
    if misses is not None:
        misses.append(key)


def _print_server_tail(log_path, n=200):
    """The last n server log lines on stdout (the log file may live in a container)."""
    if not log_path:
        return
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return
    for ln in lines:
        print(f"SERVER_LOG| {ln}", flush=True)


def measure(base_url, role, prompts, keys, max_new, tun=None, gguf=None, argv=None, log_path=None, misses=None):
    """Run the prompts; print the grammar lines; return the exit code. `argv` = the launched server args.
    `misses` (optional list) receives each key that printed REACH_MISS / REACH_UNFORCED."""
    tun = tun or {"rep_ngram": 3, "rep_min": 4}
    model = served_model(base_url)
    ents = [(key, resolve_key(key)) for key in keys]
    srcs = [s for _, e in ents if e is not None for s in e["obs"]]
    want_stats = any("stats:" in s for s in srcs)
    want_metrics = any("metric:" in s for s in srcs)
    stats0 = _fetch_json(base_url + "/v1/stats") if role != "base" and want_stats else None
    metrics0 = _fetch(base_url + "/v1/metrics") if role != "base" and want_metrics else None
    fails, reqs, served, ar_seen = [], [], 0, False
    for pid, p in prompts.items():
        runs, ptoks = [], []
        for _ in range(2 if role == "base" else 1):
            try:
                text, chunks, feats, ptok, ctok = extract(post_chat(base_url, model, p["content"], max_new))
            except (OSError, ValueError) as e:
                print(f"PARITY_REQUEST_FAILED {pid} {e}", flush=True)
                fails.append(pid)
                break
            # target_tokens is a size label, not what a model's tokenizer serves (Qwen3.6 1K -> 620), so the served
            # count is only checked for being a positive int and for base run1 == run2 (same prompt, same count)
            print(f"PARITY_PROMPT_TOKENS {pid} served={ptok}", flush=True)
            if isinstance(ptok, bool) or not isinstance(ptok, int) or ptok <= 0 or (ptoks and ptoks[0] != ptok):
                return DRIVER_INCONCLUSIVE_EXIT
            ar_seen = ar_seen or is_ar_request(feats, ctok)
            reqs.append(feats)
            served += 1
            runs.append((text, chunks))
            ptoks.append(ptok)
        else:
            leak, rep = text_checks(runs[0][0], tun["rep_ngram"], tun["rep_min"])
            _print_runs(role, pid, runs, leak, rep)
            if leak or rep:
                fails.append(pid)
    answered = []
    first = next(iter(prompts.values()), None)
    for name in STIMULI:
        if first is None or not any(e is not None and name in e["stim"] for _, e in ents):
            continue
        if name == "image" and not _argv_value(argv or [], "--mmproj")[0]:
            continue
        sid = "stim-" + name
        runs = []
        for _ in range(2 if role == "base" else 1):
            try:
                text, chunks, feats = run_stim(name, base_url, model, first["content"], max_new)
            except (OSError, ValueError) as e:
                print(f"PARITY_REQUEST_FAILED {sid} {e}", flush=True)
                fails.append(sid)
                break
            reqs.extend(feats)
            runs.append((text, chunks))
        else:
            answered.append(name)
            leak = text_checks(runs[0][0], tun["rep_ngram"], tun["rep_min"])[0]
            _print_runs(role, sid, runs, leak, 0)  # structured output: the rep check does not apply
            if leak:
                fails.append(sid)
    if role != "base":
        ctx = {"reqs": reqs, "argv": argv or [], "meta": _read_meta(gguf) if gguf else None}
        if want_stats:
            ctx["stats"] = (stats0, _fetch_json(base_url + "/v1/stats"))
        if want_metrics:
            ctx["metrics"] = (metrics0, _fetch(base_url + "/v1/metrics"))
        if log_path:
            ctx["log"] = Path(log_path).read_text(encoding="utf-8", errors="replace")
        for key, ent in ents:
            if ent is None:
                print(f"REACH_UNTRACEABLE {key}", flush=True)
            elif ent["kind"] in ("gap", "offline"):
                print(f"REACH_UNTRACEABLE {key} kind={ent['kind']}", flush=True)
            elif _unforced(ent, ctx["argv"]) is not None:
                print(f"REACH_UNFORCED {key} needs={_unforced(ent, ctx['argv'])}", flush=True)
                if misses is not None:
                    misses.append(key)
            elif ent["kind"] == "counter":
                if ent is REGISTRY["ar"]:
                    hit = ar_seen
                else:
                    hit = any(source_holds(s, ctx) for s in ent["obs"])
                if hit:
                    print(f"REACH_OK {key}", flush=True)
                else:
                    _miss(key, "counter", misses)
            elif ent["kind"] == "exercised":
                via = [s for s in ent["stim"] if s in answered]
                if via:
                    print(f"REACH_EXERCISED {key} via={via[0]}", flush=True)
                else:
                    _miss(key, "exercised", misses)
            elif ent["kind"] == "static":
                via = [s for s in ent["obs"] if source_holds(s, ctx)] if served > 0 else []
                if via:
                    print(f"REACH_STATIC {key} via={via[0]}", flush=True)
                else:
                    _miss(key, "static", misses)
    for pid in fails:
        print(f"FAIL_ITEM {pid}", flush=True)
    return 1 if fails else 0


def _spawn_server(argv, root):
    """The only process call of this module (plan.md D7 (b)): starts only the served laiath-api argv."""
    sb = pvb.server_bin(root)
    forbidden = {"gh", "git"}
    if not argv or argv[:len(sb)] != sb or Path(argv[0]).stem.lower() in forbidden:
        raise ValueError(f"argv is not the server binary: {argv[:1]}")
    fd, path = tempfile.mkstemp(prefix="regress-parity-server-", suffix=".log")
    print("PARITY_SERVER_LOG " + path, flush=True)
    proc = subprocess.Popen(argv, cwd=str(root), stdin=subprocess.DEVNULL, stdout=fd, stderr=fd)
    os.close(fd)  # the child holds its own duplicate
    proc.laiath_log = path
    return proc


def main(argv=None):
    ap = argparse.ArgumentParser(description="regression parity driver (digests only, no verdict)")
    ap.add_argument("--gguf", default=None, help="model path (required except with --list-keys)")
    ap.add_argument("--list-keys", action="store_true", help="print REGISTRY as JSON and exit (no server, no build)")
    ap.add_argument("--server-args", default="", help="extra laiath-api argv, shell-quoted")
    ap.add_argument("--reach", default="", help="comma separated reach keys (<ModelArch>:<part> | feature:<id>)")
    ap.add_argument("--policy", default=str(TRUSTED_ROOT / ".laiath" / "pr-review-policy.json"))
    ap.add_argument("--ready-timeout", type=float, default=None,
                    help="seconds to wait for readiness; unset waits until ready or the server exits")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--server-args" in argv[:-1]:  # a dash-led value would be read by argparse as an option
        i = argv.index("--server-args")
        argv[i:i + 2] = ["--server-args=" + argv[i + 1]]
    args = ap.parse_args(argv)
    if args.list_keys:
        print(json.dumps({**REGISTRY, **{a: REGISTRY[t] for a, t in ALIASES.items()}}, sort_keys=True), flush=True)
        return 0
    if not args.gguf:
        ap.error("--gguf is required (except with --list-keys)")
    role = "base" if os.environ.get("LAIATH_VALIDATION_ROLE") == "base" else "head"
    keys = [k.strip() for k in args.reach.split(",") if k.strip()]
    pkeys, max_new, tun = load_policy(args.policy)
    try:
        allp = json.loads((TRUSTED_ROOT / "workloads" / "perf-sweep" / "prompts.json").read_text(encoding="utf-8"))
        prompts = {k: allp[k] for k in pkeys}
    except (OSError, ValueError, KeyError) as e:
        print(f"PARITY_PROMPTS_MISSING {e}", flush=True)
        return DRIVER_INCONCLUSIVE_EXIT

    root = Path(os.getcwd())
    if not os.environ.get("LAIATH_PERF_SERVER_BIN", "").strip():
        pvb._import_oneapi_env()
        if pvb._build(root, diagnostics=True) != 0:
            return 1
    port = pvb._free_port()
    base_url = f"http://127.0.0.1:{port}"
    argv_s = (pvb.server_bin(root) + ["--gguf", args.gguf, "--host", "127.0.0.1", "--port", str(port)]
              + pvb.admin_args(pvb.server_bin(root)) + shlex.split(args.server_args))
    try:
        print("SERVER_ARGV " + shlex.join(str(a) for a in argv_s[len(pvb.server_bin(root)):]), flush=True)
        proc = _spawn_server(argv_s, root)
    except (OSError, ValueError) as e:
        print(f"PARITY_SERVER_FAILED cannot start {argv_s[0]}: {e}", flush=True)
        return 1
    rc, not_ready, misses = 1, False, []
    try:
        wait = float("inf") if args.ready_timeout is None else args.ready_timeout
        if not wait_ready(base_url, proc, wait):
            print(f"PARITY_SERVER_NOT_READY rc={proc.poll()}", flush=True)
            not_ready = True
        else:
            rc = measure(base_url, role, prompts, keys, max_new, tun, gguf=args.gguf,
                         argv=argv_s[len(pvb.server_bin(root)):], log_path=proc.laiath_log, misses=misses)
    finally:
        pvb._stop(proc)
    if rc != 0 or not_ready or misses:
        _print_server_tail(proc.laiath_log)
    return rc


if __name__ == "__main__":
    sys.exit(main())
