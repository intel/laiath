#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Record one MoE expert-offload metrics snapshot of a laiath-api run.

Runs a warm-up and a fixed request set, scrapes /v1/metrics before and after,
and appends one JSON line (schema laiath.moe-metrics/v1) to a history file.

    moe_metrics_recorder.py --launch --bin <laiath-api> --gguf <model> \
        --server-arg=--ssd-moe-enable --server-log server.log \
        --history history.jsonl --label baseline --check
    moe_metrics_recorder.py --url http://127.0.0.1:8080 --history h.jsonl --label x
    moe_metrics_recorder.py --url ... --history h.jsonl --label x --perf-case 4K

With `--perf-case` every measured request is that one perf-sweep prompt
(temperature 0, thinking off, radix off), repeated `--reps` times, and the row
adds `speed.agg_decode_tps` (total decode tokens over total decode time).

Every run prints `PREFILL_READ` (bytes the whole-layer prefill reads took during
the measured requests). `--replies-out P` then sends EQ_PROMPTS greedily and saves
the replies with top-2 logprobs; `--compare-replies P` sends the same requests and
judges the first divergence of each prompt against the saved margin. `--stage`
needs no server: it reads history rows and appends one stage row to `--stages`.

    moe_metrics_recorder.py --stage --history h.jsonl --stages stages.json \\
        --seed stages.round1.json --label X --ref-label R \\
        --short-label SX --short-ref-label SR

Speed (decode tok/s, TTFT) is measured client side. `delta` and `derived` cover
everything the request set did, prefill included; the `*_per_token` values are
divided by the completion tokens. `--check` compares the scraped series with the
last stderr counter lines in the server log. Standard library only.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = "laiath.moe-metrics/v1"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
READY_TIMEOUT_S = 900
PROMPTS = [
    "Explain how a CPU cache works, with a concrete example.",
    "Write a Python function that merges overlapping intervals, then explain it.",
    "Tell me a short story about a lighthouse keeper who finds a map.",
]
# Greedy-equality set: the three PROMPTS, a 2-turn conversation and a long prompt
# (128..256 served tokens), all at or below the 256-row on-demand threshold.
LONG_PROMPT = (
    "A small software team keeps its build server in a closet next to the office kitchen. "
    "Over the last month the nightly builds have become slower, and twice they failed with "
    "no clear error. The machine has an older processor, sixteen gigabytes of memory, one "
    "solid state disk that is almost full, and a fan that gets loud in the afternoon when "
    "the room warms up. Nobody has changed the build scripts, but the code base has grown, "
    "a second test suite was added, and several old build outputs were never deleted. The "
    "team cannot buy new hardware until next quarter. Suggest an ordered plan to find the "
    "cause of the slowdown and the failures, say which measurements to take first, and "
    "explain what each result would tell them before they change anything."
)
EQ_PROMPTS = [[{"role": "user", "content": p}] for p in PROMPTS] + [
    [{"role": "user", "content": "What is a hash table?"},
     {"role": "assistant", "content": "A hash table stores key and value pairs and finds a "
                                      "value by hashing its key to a bucket."},
     {"role": "user", "content": "What happens when two keys land in the same bucket?"}],
    [{"role": "user", "content": LONG_PROMPT}],
]
EQ_MAX_TOKENS = 64
# Keep rule and near-tie bounds of `--stage` and `--compare-replies`.
FLIP_MARGIN = 2.0  # docs/features/model-forward-contract.md, near-tie rule
MIN_DECODE_RATIO = 0.98
MIN_TTFT_GAIN_PCT = 2.0
PREFILL_READ_SERIES = "laiath_moe_offload_prefill_read_bytes"
PROMPTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                            "workloads", "perf-sweep", "prompts.json")
LEAK_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
PREFIX = "laiath_moe_"
HIST = "laiath_moe_page_ins_per_forward"
LE = ["0", "4", "16", "32", "64", "128", "256", "+Inf"]

# slug -> (log tag, --require family)
TAGS = {
    "moe_tiers_stats": ("[moe_tiers] stats ", "tiers"),
    "moe_tiers_paging": ("[moe_tiers] paging ", "paging"),
    "moe_cpu_stats": ("[moe_cpu] stats ", "cpu"),
    "moe_cpu_hot": ("[moe_cpu] hot ", "hot"),
    "q4m_bubble": ("[q4m_offload] bubble ", "bubble"),
}


def series(name, **labels):
    """Canonical series key: name{k="v",...} with sorted label names."""
    if not labels:
        return name
    return name + "{" + ",".join(f'{k}="{labels[k]}"' for k in sorted(labels)) + "}"


# Log field -> series, for the fields that are one scalar series each.
# A `*_us` field maps to a seconds series and is compared after /1e6.
FIELD_SERIES = {
    "moe_tiers_stats": {
        "vram_hits": series("laiath_moe_tier_lookups_total", source="vram"),
        "host_hits": series("laiath_moe_tier_lookups_total", source="host"),
        "ssd_reads": series("laiath_moe_tier_lookups_total", source="ssd"),
        "ssd_rereads": "laiath_moe_tier_ssd_rereads_total",
        "h2d_bytes": series("laiath_moe_tier_copy_bytes_total", dir="h2d"),
        "d2h_bytes": series("laiath_moe_tier_copy_bytes_total", dir="d2h"),
        "demotions": "laiath_moe_tier_demotions_total",
        "host_drops": "laiath_moe_tier_host_drops_total",
        "vram_used": series("laiath_moe_tier_occupancy", tier="vram"),
        "host_used": series("laiath_moe_tier_occupancy", tier="host"),
        "distinct_cached": "laiath_moe_tier_distinct_cached",
        "accounting_ok": "laiath_moe_tier_accounting_ok",
    },
    "moe_tiers_paging": {
        "fwds": HIST + "_count",
        "fwd_page_ins": HIST + "_sum",
        "fwd_open": "laiath_moe_page_ins_open_forward",
        "ssd_read_us": "laiath_moe_tier_ssd_read_seconds_total",
    },
    "moe_cpu_stats": {
        "windows": "laiath_moe_cpu_windows_total",
        "experts_cpu": series("laiath_moe_cpu_experts_total", device="cpu"),
        "experts_gpu": series("laiath_moe_cpu_experts_total", device="gpu"),
        "combines": "laiath_moe_cpu_combines_total",
        "combine_skipped": "laiath_moe_cpu_combine_skipped_total",
        "join_timeouts": "laiath_moe_cpu_join_timeouts_total",
        "abandoned": "laiath_moe_cpu_abandoned_total",
        "cpu_us_med": "laiath_moe_cpu_us_per_expert_median",
    },
    "moe_cpu_hot": {
        **{f"b{u}": series("laiath_moe_reuse_episodes", state="closed", uses=u)
           for u in ("1", "2", "3", "4", "5_8", "9p")},
        **{f"o{u}": series("laiath_moe_reuse_episodes", state="open", uses=u)
           for u in ("1", "2", "3", "4", "5_8", "9p")},
        **{f"gap{g}": series("laiath_moe_reuse_gap_total", gap=g)
           for g in ("1", "2_4", "5_16", "17_64", "65p")},
        "closed_host": series("laiath_moe_reuse_closed_total", **{"from": "host"}),
        "closed_ssd": series("laiath_moe_reuse_closed_total", **{"from": "ssd"}),
        "gate_promotions": "laiath_moe_hot_gate_promotions_total",
    },
    "q4m_bubble": {
        "calls": "laiath_moe_bubble_calls_total",
        "rows": "laiath_moe_bubble_rows_total",
        "d2h_wait_us": "laiath_moe_bubble_d2h_wait_seconds_total",
        "host_us": "laiath_moe_bubble_host_seconds_total",
    },
}

# --require family -> metric names that must be present.
REQUIRED = {
    "tiers": ["laiath_moe_tier_" + n for n in (
        "lookups_total", "ssd_rereads_total", "copy_bytes_total", "demotions_total",
        "host_drops_total", "occupancy", "distinct_cached", "accounting_ok")],
    "paging": [HIST + "_bucket", HIST + "_sum", HIST + "_count", "laiath_moe_layer_page_ins_total",
               "laiath_moe_tier_ssd_read_seconds_total", "laiath_moe_page_ins_open_forward"],
    "hot": ["laiath_moe_reuse_episodes", "laiath_moe_reuse_gap_total", "laiath_moe_reuse_closed_total",
            "laiath_moe_hot_gate_promotions_total"],
    "cpu": ["laiath_moe_cpu_" + n for n in (
        "experts_total", "windows_total", "combines_total", "combine_skipped_total",
        "join_timeouts_total", "abandoned_total", "rows_windows_total")],
    "bubble": ["laiath_moe_bubble_" + n for n in (
        "calls_total", "rows_total", "d2h_wait_seconds_total", "host_seconds_total")],
}


def say(text):
    print(text, flush=True)


def parse_metrics(text):
    """Prometheus text -> ({series: value}, {metric name: type})."""
    values, types = {}, {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            parts = line.split()
            types[parts[2]] = parts[3]
            continue
        m = re.match(r"^([A-Za-z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)", line)
        if not m:
            continue
        labels = dict(re.findall(r'(\w+)="((?:\\.|[^"\\])*)"', m.group(2) or ""))
        try:
            values[series(m.group(1), **labels)] = float(m.group(3))
        except ValueError:
            continue
    return values, types


def last_line(log, tag):
    for line in reversed(log.splitlines()):
        if tag in line:
            return line[line.index(tag):].rstrip()
    return None


def expected_series(slug, line):
    """[(field, series, value)] the last log line of `slug` says the metrics carry."""
    kv = dict(re.findall(r"(\w+)=(\S+)", line))
    out = []
    for field, key in FIELD_SERIES[slug].items():
        try:
            value = float(kv[field])
        except (KeyError, ValueError):
            continue  # absent from the line, or `na` / `none`
        out.append((field, key, value / 1e6 if field.endswith("_us") else value))
    if slug == "moe_tiers_paging":
        total = 0
        counts = [c for c in kv.get("fwd_hist", "").split(",") if c.isdigit()]
        for le, count in zip(LE, counts):
            total += int(count)
            out.append((f"fwd_hist[{le}]", series(HIST + "_bucket", le=le), float(total)))
        for source in ("host", "ssd"):
            counts = [c for c in kv.get(f"layer_{source}", "").split(",") if c.isdigit()]
            for layer, count in enumerate(counts):
                key = series("laiath_moe_layer_page_ins_total", layer=layer, source=source)
                out.append((f"layer_{source}[{layer}]", key, float(count)))
    if slug == "moe_cpu_stats":
        for rows, count in re.findall(r"(\d+):(\d+)", kv.get("rows_hist", "")):
            key = series("laiath_moe_cpu_rows_windows_total", rows=rows)
            out.append((f"rows_hist[{rows}]", key, float(count)))
    return out


def check_agreement(values, log, require):
    ok = True
    for slug, (tag, family) in TAGS.items():
        line = last_line(log, tag)
        if line is None:
            say(f"AGREE tag={slug} absent=1")
            ok = ok and family not in require
            continue
        fields = expected_series(slug, line)
        bad = [(f, v, values.get(k)) for f, k, v in fields
               if values.get(k) is None or abs(values[k] - v) > 1e-6]
        first = f" first={bad[0][0]}:{bad[0][1]:g}!={bad[0][2]}" if bad else ""
        say(f"AGREE tag={slug} fields={len(fields)} mismatched={len(bad)}{first}")
        ok = ok and not bad and bool(fields)
    return ok


def check_paging(values, require):
    if "paging" not in require and HIST + "_count" not in values:
        return True

    def layer_sum(source):
        return sum(v for k, v in values.items()
                   if k.startswith("laiath_moe_layer_page_ins_total{") and f'source="{source}"' in k)

    def lookups(source):
        return values.get(series("laiath_moe_tier_lookups_total", source=source))

    fwds = values.get(HIST + "_count")
    closed = values.get(HIST + "_sum")
    opened = values.get("laiath_moe_page_ins_open_forward")
    host, ssd = lookups("host"), lookups("ssd")
    results = {
        "hist_count_eq": fwds is not None and values.get(series(HIST + "_bucket", le="+Inf")) == fwds,
        "layer_host_eq": host is not None and layer_sum("host") == host,
        "layer_ssd_eq": ssd is not None and layer_sum("ssd") == ssd,
        "open_plus_closed_eq": None not in (closed, opened, host, ssd) and closed + opened == host + ssd,
    }
    say(f"PAGING_SUM fwds={int(fwds or 0)} " + " ".join(f"{k}={int(v)}" for k, v in results.items()))
    return all(results.values())


def check_series(values, require):
    names = {k.split("{", 1)[0] for k in values}
    needed = [n for family in require for n in REQUIRED[family]]
    missing = [n for n in needed if n not in names]
    say(f"SERIES required={len(needed)} missing={','.join(missing) or 'none'}")
    return not missing


def run_checks(values, log, require):
    results = [check_agreement(values, log, require), check_paging(values, require),
               check_series(values, require)]
    return all(results)


def ratio(num, den):
    return None if num is None or not den else num / den


def build_record(args, recipe, requests, before, after, types):
    delta, gauges, hist = {}, {}, {}
    for key, value in after.items():
        if not key.startswith(PREFIX):
            continue
        name = key.split("{", 1)[0]
        if name == HIST + "_bucket":
            hist[re.search(r'le="([^"]*)"', key).group(1)] = value - before.get(key, 0)
        elif types.get(name) == "counter":
            delta[key] = value - before.get(key, 0)
        elif types.get(name) == "gauge":
            gauges[key] = value
    tokens = sum(r["completion_tokens"] for r in requests)
    vram, host, ssd = (delta.get(series("laiath_moe_tier_lookups_total", source=s))
                       for s in ("vram", "host", "ssd"))
    cpu, gpu = (delta.get(series("laiath_moe_cpu_experts_total", device=d)) for d in ("cpu", "gpu"))
    lookups = None if None in (vram, host, ssd) else vram + host + ssd
    page_ins = None if None in (host, ssd) else host + ssd
    ssd_s = delta.get("laiath_moe_tier_ssd_read_seconds_total")
    return {
        "schema": SCHEMA,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "label": args.label,
        "note": args.note,
        "git_sha": args.git_sha,
        "recipe": recipe,
        "speed": {
            "median_decode_tps": median([r["decode_tps"] for r in requests]),
            "median_ttft_s": median([r["ttft_s"] for r in requests]),
            "requests": requests,
        },
        "delta": delta,
        "gauges": gauges,
        "hist": {"page_ins_per_forward": hist},
        "derived": {
            "vram_hit_rate": ratio(vram, lookups),
            "page_ins_per_token": ratio(page_ins, tokens),
            "ssd_reads_per_token": ratio(ssd, tokens),
            "h2d_bytes_per_token": ratio(delta.get(series("laiath_moe_tier_copy_bytes_total", dir="h2d")), tokens),
            "cpu_expert_share": ratio(cpu, None if None in (cpu, gpu) else cpu + gpu),
            "ssd_read_ms_per_token": ratio(None if ssd_s is None else ssd_s * 1000, tokens),
        },
    }


def median(numbers):
    present = sorted(n for n in numbers if n is not None)
    if not present:
        return None
    mid = len(present) // 2
    return present[mid] if len(present) % 2 else (present[mid - 1] + present[mid]) / 2


def get_text(url, path, timeout=30):
    with OPENER.open(url + path, timeout=timeout) as resp:
        return resp.read().decode()


def scrape_settled(url):
    """Scrape /v1/metrics once the expert series stop moving (the engine
    publishes its counter lines at request end, after the reply is sent)."""
    time.sleep(2)
    previous = parse_metrics(get_text(url, "/v1/metrics"))
    for _ in range(30):
        time.sleep(1)
        current = parse_metrics(get_text(url, "/v1/metrics"))
        same = {k: v for k, v in current[0].items() if k.startswith(PREFIX)} == \
            {k: v for k, v in previous[0].items() if k.startswith(PREFIX)}
        previous = current
        if same:
            break
    return previous


def request_body(model, prompt, max_tokens, perf=False):
    """Chat request; `perf` uses the fields of workloads/tests_e2e/test_perf_sweep.py."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if perf:
        body["thinking"] = False
        body["extras"] = {"engine.disable_radix": "true"}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def chat(url, model, prompt, max_tokens, perf=False):
    """One streamed request; decode tok/s is measured from the first token on."""
    body = request_body(model, prompt, max_tokens, perf)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    result = {"http": 0, "completion_tokens": 0, "ttft_s": None, "decode_tps": None, "leak": 0, "finish": None}
    start = time.time()
    first = last = None
    usage, features, text = {}, {}, []
    try:
        with OPENER.open(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                features = (event.get("laiath_metrics") or {}).get("features") or features
                for choice in event.get("choices") or []:
                    result["finish"] = choice.get("finish_reason") or result["finish"]
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content")
                    if piece:
                        last = time.time()
                        first = first or last
                        text.append(piece)
            result["http"] = resp.status
    except urllib.error.HTTPError as err:
        result["http"] = err.code
        return result
    except (OSError, ValueError) as err:
        say(f"REQUEST_ERROR {type(err).__name__}: {err}")
        return result
    joined = "".join(text)
    out = usage.get("completion_tokens", 0)
    result["completion_tokens"] = out
    result["leak"] = int(any(t in joined for t in LEAK_TOKENS))
    if isinstance(features, str):
        features = json.loads(features)
    result["mtp"] = {k: features.get(k) for k in ("m5_mtp_drafted", "m5_mtp_accepted", "m5_cycles")}
    if first is not None:
        result["ttft_s"] = round(first - start, 3)
        if last > first and out > 1:
            result["decode_tps"] = round((out - 1) / (last - first), 2)
            result["decode_s"] = last - first
    return result


def eq_body(model, messages):
    """Non-streamed greedy request with top-2 logprobs; radix off, so every arm
    prefills the whole prompt even after the measured requests saw it."""
    return {
        "model": model,
        "messages": messages,
        "max_tokens": EQ_MAX_TOKENS,
        "temperature": 0,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 2,
        "chat_template_kwargs": {"enable_thinking": False},
        "extras": {"engine.disable_radix": "true"},
    }


def eq_reply(idx, response):
    """Saved form of one non-streamed reply; raises when it cannot be compared."""
    choice = response["choices"][0]
    if choice.get("finish_reason") not in ("stop", "length"):
        raise ValueError(f"finish={choice.get('finish_reason')}")
    tokens = [{"token": t["token"], "logprob": t["logprob"],
               "top2": [[a["token"], a["logprob"]] for a in t["top_logprobs"][:2]]}
              for t in (choice.get("logprobs") or {}).get("content") or []]
    if not tokens or any(len(t["top2"]) != 2 for t in tokens):
        raise ValueError("reply carries no top-2 logprobs")
    return {"idx": idx, "text": choice["message"].get("content") or "",
            "prompt_tokens": response["usage"]["prompt_tokens"], "tokens": tokens}


def eq_requests(url, model):
    """One entry per EQ prompt; None for a request that failed."""
    replies = []
    for idx, messages in enumerate(EQ_PROMPTS, 1):
        req = urllib.request.Request(url + "/v1/chat/completions",
                                     json.dumps(eq_body(model, messages)).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with OPENER.open(req, timeout=900) as resp:
                replies.append(eq_reply(idx, json.loads(resp.read().decode())))
        except (OSError, ValueError, KeyError, IndexError) as err:
            say(f"EQ_ERROR idx={idx} {type(err).__name__}: {err}")
            replies.append(None)
    return replies


def logprobs_sane(replies):
    """(positions, ok): the emitted token is top2[0] and 0 >= lp1 >= lp2 everywhere."""
    positions, ok = 0, True
    for reply in replies:
        for t in reply["tokens"]:
            (first, lp1), (_, lp2) = t["top2"]
            positions += 1
            ok = ok and t["token"] == first and 0 >= lp1 >= lp2
    return positions, ok and positions > 0


def first_divergence(ref, new):
    """(position, reference top1-top2 margin) or None. The margin is None when the
    reference reply ended before the position, so it has no distribution there."""
    a, b = [t["token"] for t in ref["tokens"]], [t["token"] for t in new["tokens"]]
    if a == b:
        return None
    pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if pos >= len(a):
        return pos, None
    top2 = ref["tokens"][pos]["top2"]
    return pos, top2[0][1] - top2[1][1]


def compare_replies(ref, new):
    """Print the EQ and GREEDY_EQ lines; the number of flips outside a near-tie.
    A divergence without a reference margin counts as a flip."""
    by_idx = {r["idx"]: r for r in ref}
    equal = diverged = flips = 0
    for reply in new:
        head = f"EQ idx={reply['idx']} prompt_tokens={reply['prompt_tokens']}"
        found = first_divergence(by_idx[reply["idx"]], reply)
        if found is None:
            equal += 1
            say(f"{head} result=equal")
            continue
        pos, margin = found
        diverged += 1
        flips += margin is None or margin >= FLIP_MARGIN
        say(f"{head} result=diverged pos={pos} margin={'na' if margin is None else f'{margin:.4f}'}")
    say(f"GREEDY_EQ prompts={len(new)} equal={equal} diverged={diverged} "
        f"flips_over_margin={flips} margin_min={FLIP_MARGIN}")
    return flips


def prefill_read_delta(before, after):
    """Growth of the whole-layer prefill read counter; `na` when it is not exported."""
    if PREFILL_READ_SERIES not in before or PREFILL_READ_SERIES not in after:
        return "na"
    return int(after[PREFILL_READ_SERIES] - before[PREFILL_READ_SERIES])


def finish_eq(args, eq_before, replies, eq_after):
    """Print the EQ lines of `--replies-out` / `--compare-replies`; True when they pass."""
    say(f"PREFILL_READ_EQ label={args.label} bytes={prefill_read_delta(eq_before, eq_after)} ")
    if any(r is None for r in replies):
        say("EQ_INVALID replies_not_completed: nothing written or compared")
        return False
    if args.replies_out:
        positions, sane = logprobs_sane(replies)
        with open(args.replies_out, "w", encoding="utf-8") as f:
            json.dump(replies, f)
        say(f"LOGPROBS_SANE label={args.label} positions={positions} ok={int(sane)}")
        return sane
    return compare_replies(args.ref_replies, replies) == 0


def mean(numbers):
    present = [n for n in numbers if n is not None]
    return sum(present) / len(present) if present else None


def arm_rows(history, prefix, perf):
    """Latest history row of each `<prefix>-b<n>` label; two boots are needed."""
    latest = {}
    for row in history:
        label = row.get("label") or ""
        if re.fullmatch(re.escape(prefix) + r"-b\d+", label) and ("perf_case" in row["recipe"]) == perf:
            latest[label] = row
    if len(latest) < 2:
        raise ValueError(f"history has {len(latest)} of 2 boot rows for {prefix}-b* (perf_case={int(perf)})")
    return [latest[label] for label in sorted(latest)]


def speed_mean(rows, key):
    values = [r["speed"].get(key) for r in rows]
    if any(v is None for v in values):
        raise ValueError(f"row without speed.{key}: {','.join(r['label'] for r in rows)}")
    return sum(values) / len(values)


def perf_tps(row):
    value = row["speed"].get("agg_decode_tps") or row["speed"].get("median_decode_tps")
    if value is None:
        raise ValueError(f"row without decode speed: {row['label']}")
    return value


def recipe_args(argv):
    """Server options of a recorded argv: binary, model file and port removed."""
    out, skip = [], False
    for arg in argv[3:]:
        if not skip and arg != "--port" and not arg.startswith("--port="):
            out.append(arg)
        skip = arg == "--port"
    return out


def stage_row(history, stages, label, ref_label, short_label, short_ref_label):
    """(stage row, used history rows, figures of the STAGE and DECODE_RATIO lines)."""
    new4, ref4 = arm_rows(history, label, True), arm_rows(history, ref_label, True)
    short_new, short_ref = arm_rows(history, short_label, False), arm_rows(history, short_ref_label, False)
    cases = {r["recipe"]["perf_case"] for r in new4 + ref4}
    if len(cases) != 1:
        raise ValueError(f"mixed perf cases: {','.join(sorted(cases))}")
    perf_case = cases.pop()
    best = [s for s in stages if s.get("kept") and "perf_case" not in s]
    if not best:
        raise ValueError("no kept short-prompt stage to compare against (--stages / --seed)")
    best = max(best, key=lambda s: s["mean_tps"])
    best_ttft = mean(best["ttft_s"])
    ttft_ref = speed_mean(short_ref, "median_ttft_s")
    ttft_new = speed_mean(short_new, "median_ttft_s")
    tps = [perf_tps(r) for r in new4]
    fig = {
        "short_ttft_ref": ttft_ref,
        "short_ttft_new": ttft_new,
        "gain": (ttft_ref - ttft_new) / ttft_ref * 100,
        "perf_case": perf_case,
        "decode_ratio": mean(tps) / mean([perf_tps(r) for r in ref4]),
        "best_so_far": best["label"],
        "best_gain": (best_ttft - ttft_new) / best_ttft * 100,
        "short_ratio": speed_mean(short_new, "median_decode_tps") / speed_mean(short_ref, "median_decode_tps"),
    }
    kept = (fig["gain"] > MIN_TTFT_GAIN_PCT and fig["best_gain"] > MIN_TTFT_GAIN_PCT
            and fig["decode_ratio"] >= MIN_DECODE_RATIO)
    mean_tps = round(mean(tps), 2)
    same_case = [s["mean_tps"] for s in stages if s.get("kept") and s.get("perf_case") == perf_case]
    if kept:
        same_case.append(mean_tps)
    keys = sorted({k for r in new4 for k in r["derived"]})
    recipe = new4[-1]["recipe"]
    row = {
        "label": label,
        "note": new4[-1].get("note", ""),
        "ts": new4[-1]["ts"],
        "env": recipe.get("env", {}),
        "args": recipe_args(recipe.get("argv", [])),
        "runs_ok": len(new4),
        "tps": tps,
        "ttft_s": [r["speed"]["median_ttft_s"] for r in new4],
        "derived": {k: mean([r["derived"].get(k) for r in new4]) for k in keys},
        "kept": kept,
        "mean_tps": mean_tps,
        "best_tps_after": max(same_case, default=None),
        "perf_case": perf_case,
        "short_ttft_s": round(ttft_new, 3),
        "short_decode_ratio": round(fig["short_ratio"], 4),
    }
    return row, new4 + ref4 + short_new + short_ref, fig


def stage(args):
    """`--stage`: append one stage row to `--stages`; no server involved."""
    with open(args.history, encoding="utf-8") as f:
        history = [json.loads(line) for line in f if line.strip()]
    source = args.stages if os.path.exists(args.stages) else args.seed
    stages = []
    if source:
        with open(source, encoding="utf-8") as f:
            stages = json.load(f)
    row, used, fig = stage_row(history, stages, args.label, args.ref_label,
                               args.short_label, args.short_ref_label)
    for r in used:
        say(f"STAGE_ROW label={r['label']} ts={r['ts']}")
    with open(args.stages + ".new", "w", encoding="utf-8") as f:
        json.dump(stages + [row], f, indent=2)
    os.replace(args.stages + ".new", args.stages)
    say(f"STAGE label={args.label} kept={int(row['kept'])} short_ttft_ref={fig['short_ttft_ref']:.3f} "
        f"short_ttft_new={fig['short_ttft_new']:.3f} short_ttft_gain_pct={fig['gain']:.2f} "
        f"perf_case={fig['perf_case']} decode_ratio={fig['decode_ratio']:.4f} "
        f"best_so_far={fig['best_so_far']} best_ttft_gain_pct={fig['best_gain']:.2f}")
    ratio_ok = fig["short_ratio"] >= MIN_DECODE_RATIO
    say(f"DECODE_RATIO short new_over_ref={fig['short_ratio']:.4f} min={MIN_DECODE_RATIO} ok={int(ratio_ok)}")
    return 0 if ratio_ok else 1


def agg_decode_tps(requests):
    """Total decode tokens over total decode time (first token excluded, as in decode_tps)."""
    timed = [r for r in requests if r.get("decode_s")]
    value = ratio(sum(r["completion_tokens"] - 1 for r in timed), sum(r["decode_s"] for r in timed))
    return None if value is None else round(value, 2)


def mtp_derived(requests):
    """MTP accept figures summed over the replies that carry counts; {} when none drafted."""
    counts = [r["mtp"] for r in requests if (r.get("mtp") or {}).get("m5_mtp_drafted")]
    if not counts:
        return {}
    drafted, accepted, cycles = (sum(c.get(k) or 0 for c in counts)
                                 for k in ("m5_mtp_drafted", "m5_mtp_accepted", "m5_cycles"))
    out = {"mtp_accept_rate": accepted / drafted}
    if cycles:
        out["mtp_accept_len"] = accepted / cycles + 1  # tokens per round, bonus token included
    return out


def load_perf_prompt(path, label):
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    if label not in cases:
        raise ValueError(f"unknown --perf-case {label!r}; {path} has: {', '.join(cases)}")
    return cases[label]["content"]


def run_requests(url, max_tokens, perf_prompt=None, reps=3, log_path=None, eq=False):
    """Warm-up, scrape, the measured prompts, scrape; with `eq` then the EQ
    requests and one more scrape. The log is read before the EQ requests, so it
    matches the after scrape that `--check` compares it with."""
    model = json.loads(get_text(url, "/v1/models"))["data"][0]["id"]
    perf = perf_prompt is not None
    prompts = [perf_prompt] * reps if perf else PROMPTS
    # The first use JIT-compiles kernels.
    warm = chat(url, model, perf_prompt if perf else "Say hello.", 32, perf)
    if not reply_completed(warm):
        raise RuntimeError(f"warm-up request failed: http={warm['http']} finish={warm['finish']}")
    before, _ = scrape_settled(url)
    requests = []
    for idx, prompt in enumerate(prompts, 1):
        r = chat(url, model, prompt, max_tokens, perf)
        say(f"REPLY idx={idx} http={r['http']} finish={r['finish']} tokens={r['completion_tokens']} "
            f"leak={r['leak']} decode_tps={r['decode_tps']} ttft_s={r['ttft_s']}")
        requests.append({"prompt_idx": idx, **r})
    after, types = scrape_settled(url)
    log_text = read_log(log_path)
    extra = None
    if eq:
        replies = eq_requests(url, model)
        extra = (after, replies, scrape_settled(url)[0])
    return requests, before, after, types, log_text, extra


def server_port(server_args, url):
    for i, arg in enumerate(server_args):
        if arg == "--port" and i + 1 < len(server_args):
            return int(server_args[i + 1])
        if arg.startswith("--port="):
            return int(arg.split("=", 1)[1])
    return urllib.parse.urlsplit(url).port or 8080


def server_argv(binary, gguf, server_args, port):
    """laiath-api command line; the model file flag is `--gguf` (laiath-api.rs Args)."""
    argv = [binary, "--gguf", gguf, *server_args]
    if not any(a == "--port" or a.startswith("--port=") for a in server_args):
        argv += ["--port", str(port)]
    return argv


def read_log(path):
    if not path:
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def answers(url):
    try:
        get_text(url, "/v1/models", timeout=5)
        return True
    except OSError:
        return False


def measure(args):
    """(recipe, requests, before, after, types, log text at the after scrape, EQ result or None)."""
    eq = bool(args.replies_out or args.compare_replies)
    if not args.launch:
        url = args.url.rstrip("/")
        result = run_requests(url, args.max_tokens, args.perf_prompt, args.reps, args.server_log, eq)
        return ({"url": url, "argv": [], "env": {}}, *result)

    port = server_port(args.server_arg, args.url)
    url = f"http://127.0.0.1:{port}"
    if answers(url):
        raise RuntimeError(f"a server already answers at {url}; stop it first")
    argv = server_argv(args.bin, args.gguf, args.server_arg, port)
    say("SERVER_ARGV " + " ".join(argv))
    # LAIATH_* settings are part of the recipe; credential-like names are not recorded.
    env = {k: v for k, v in sorted(os.environ.items())
           if k.startswith("LAIATH_") and not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k)}
    with open(args.server_log, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    try:
        started = time.time()
        while not answers(url):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited rc={proc.returncode}, see {args.server_log}")
            if time.time() - started > READY_TIMEOUT_S:
                raise RuntimeError(f"server not ready after {READY_TIMEOUT_S} s, see {args.server_log}")
            time.sleep(3)
        say(f"PHASE ready load_s={time.time() - started:.1f}")
        result = run_requests(url, args.max_tokens, args.perf_prompt, args.reps, args.server_log, eq)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return ({"argv": argv, "env": env}, *result)


def fmt(value, digits=4):
    return "nan" if value is None else f"{value:.{digits}f}"


def reply_completed(r):
    """HTTP 200 alone is not success: an engine failure mid-stream still answers 200
    and ends the stream with finish_reason "error" (protocol/openai/mod.rs)."""
    return r["http"] == 200 and r.get("finish") in ("stop", "length")


def record(args):
    # Read before the server starts, so a wrong label fails at once.
    args.perf_prompt = load_perf_prompt(args.prompts_json, args.perf_case) if args.perf_case else None
    if args.compare_replies:
        with open(args.compare_replies, encoding="utf-8") as f:
            args.ref_replies = json.load(f)
    recipe, requests, before, after, types, log_text, eq = measure(args)
    say(f"PREFILL_READ label={args.label} bytes={prefill_read_delta(before, after)} ")
    failed = [r["prompt_idx"] for r in requests if not reply_completed(r)]
    if failed:
        say(f"RUN_INVALID replies_not_completed={','.join(map(str, failed))}: no history row written")
    ok = not failed and all(not r["leak"] for r in requests)
    if not failed:
        rows = [{k: r[k] for k in ("prompt_idx", "completion_tokens", "ttft_s", "decode_tps")}
                for r in requests]
        rec = build_record(args, recipe, rows, before, after, types)
        if args.perf_case:
            rec["recipe"].update(perf_case=args.perf_case, max_tokens=args.max_tokens)
            rec["speed"]["agg_decode_tps"] = agg_decode_tps(requests)
            rec["derived"].update(mtp_derived(requests))
        with open(args.history, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        with open(args.history, encoding="utf-8") as f:
            lines = sum(1 for _ in f)
        say(f"SNAPSHOT label={args.label} history={args.history} lines={lines} "
            f"median_decode_tps={fmt(rec['speed']['median_decode_tps'], 2)} "
            f"median_ttft_s={fmt(rec['speed']['median_ttft_s'], 3)} "
            f"page_ins_per_token={fmt(rec['derived']['page_ins_per_token'])} "
            f"vram_hit_rate={fmt(rec['derived']['vram_hit_rate'])}")
    if eq is not None:
        ok = finish_eq(args, *eq) and ok
    if args.min_decode_tps is not None:
        tps = median([r["decode_tps"] for r in requests])
        passed = tps is not None and tps >= args.min_decode_tps
        say(f"TPS_FLOOR median={fmt(tps, 2)} min={args.min_decode_tps} ok={int(passed)}")
        ok = ok and passed
    if args.check:
        say(f"INIT_LINE {last_line(log_text, '[moe_cpu] init ') or 'none'}")
        ok = run_checks(after, log_text, args.require) and ok
        panics = read_log(args.server_log).count("panicked at")
        say(f"PANICS n={panics}")
        ok = ok and panics == 0
    return 0 if ok else 1


SELFTEST_LOG = """\
[moe_tiers] stats vram_hits=1 host_hits=1 ssd_reads=1 ssd_rereads=0 h2d_bytes=1 d2h_bytes=1
[moe_tiers] stats vram_hits=100 host_hits=20 ssd_reads=10 ssd_rereads=3 smoe_subs=0 host_demand=0 h2d_bytes=4096 d2h_bytes=2048 demotions=5 host_drops=2 vram_used=128 host_used=64 distinct_cached=192 accounting_ok=1 drains=0
[moe_tiers] paging fwds=8 fwd_page_ins=28 fwd_open=2 fwd_hist=1,2,3,1,0,0,0,1 ssd_read_us=2500000 layer_host=12,8 layer_ssd=4,6
[moe_cpu] stats windows=6 experts_cpu=30 experts_gpu=40 combines=5 combine_skipped=1 join_timeouts=0 abandoned=0 cpu_us_med=na rows_hist=1:4,3:2 staged_to_cpu=0
[moe_cpu] hot episodes=3 b1=1 b2=0 b3=0 b4=0 b5_8=0 b9p=0 o1=2 o2=0 o3=0 o4=0 o5_8=0 o9p=0 open=2 closed_host=1 closed_ssd=0 gap1=4 gap2_4=0 gap5_16=0 gap17_64=0 gap65p=0 promote_after=off gate_promotions=0
[q4m_offload] bubble calls=7 rows=9 d2h_wait_us=1500000 host_us=250000
"""


# Prometheus text as laiath-api renders it for SELFTEST_LOG (written out by hand,
# so a wrong series name in the tables above shows as a mismatch).
SELFTEST_METRICS = """\
# TYPE laiath_moe_tier_lookups_total counter
laiath_moe_tier_lookups_total{source="vram"} 100
laiath_moe_tier_lookups_total{source="host"} 20
laiath_moe_tier_lookups_total{source="ssd"} 10
laiath_moe_tier_ssd_rereads_total 3
laiath_moe_tier_copy_bytes_total{dir="h2d"} 4096
laiath_moe_tier_copy_bytes_total{dir="d2h"} 2048
laiath_moe_tier_demotions_total 5
laiath_moe_tier_host_drops_total 2
laiath_moe_tier_occupancy{tier="vram"} 128
laiath_moe_tier_occupancy{tier="host"} 64
laiath_moe_tier_distinct_cached 192
laiath_moe_tier_accounting_ok 1
laiath_moe_page_ins_per_forward_bucket{le="0"} 1
laiath_moe_page_ins_per_forward_bucket{le="4"} 3
laiath_moe_page_ins_per_forward_bucket{le="16"} 6
laiath_moe_page_ins_per_forward_bucket{le="32"} 7
laiath_moe_page_ins_per_forward_bucket{le="64"} 7
laiath_moe_page_ins_per_forward_bucket{le="128"} 7
laiath_moe_page_ins_per_forward_bucket{le="256"} 7
laiath_moe_page_ins_per_forward_bucket{le="+Inf"} 8
laiath_moe_page_ins_per_forward_sum 28
laiath_moe_page_ins_per_forward_count 8
laiath_moe_page_ins_open_forward 2
laiath_moe_tier_ssd_read_seconds_total 2.5
laiath_moe_layer_page_ins_total{layer="0",source="host"} 12
laiath_moe_layer_page_ins_total{layer="1",source="host"} 8
laiath_moe_layer_page_ins_total{layer="0",source="ssd"} 4
laiath_moe_layer_page_ins_total{layer="1",source="ssd"} 6
laiath_moe_cpu_windows_total 6
laiath_moe_cpu_experts_total{device="cpu"} 30
laiath_moe_cpu_experts_total{device="gpu"} 40
laiath_moe_cpu_combines_total 5
laiath_moe_cpu_combine_skipped_total 1
laiath_moe_cpu_join_timeouts_total 0
laiath_moe_cpu_abandoned_total 0
laiath_moe_cpu_rows_windows_total{rows="1"} 4
laiath_moe_cpu_rows_windows_total{rows="3"} 2
laiath_moe_reuse_episodes{state="closed",uses="1"} 1
laiath_moe_reuse_episodes{state="closed",uses="2"} 0
laiath_moe_reuse_episodes{state="closed",uses="3"} 0
laiath_moe_reuse_episodes{state="closed",uses="4"} 0
laiath_moe_reuse_episodes{state="closed",uses="5_8"} 0
laiath_moe_reuse_episodes{state="closed",uses="9p"} 0
laiath_moe_reuse_episodes{state="open",uses="1"} 2
laiath_moe_reuse_episodes{state="open",uses="2"} 0
laiath_moe_reuse_episodes{state="open",uses="3"} 0
laiath_moe_reuse_episodes{state="open",uses="4"} 0
laiath_moe_reuse_episodes{state="open",uses="5_8"} 0
laiath_moe_reuse_episodes{state="open",uses="9p"} 0
laiath_moe_reuse_gap_total{gap="1"} 4
laiath_moe_reuse_gap_total{gap="2_4"} 0
laiath_moe_reuse_gap_total{gap="5_16"} 0
laiath_moe_reuse_gap_total{gap="17_64"} 0
laiath_moe_reuse_gap_total{gap="65p"} 0
laiath_moe_reuse_closed_total{from="host"} 1
laiath_moe_reuse_closed_total{from="ssd"} 0
laiath_moe_hot_gate_promotions_total 0
laiath_moe_bubble_calls_total 7
laiath_moe_bubble_rows_total 9
laiath_moe_bubble_d2h_wait_seconds_total 1.5
laiath_moe_bubble_host_seconds_total 0.25
"""


def selftest_eq():
    """PREFILL_READ delta, the reply comparison and the logprob sanity check."""
    key = PREFILL_READ_SERIES
    read_ok = (prefill_read_delta({key: 5.0}, {key: 12.0}) == 7 and prefill_read_delta({key: 5.0}, {key: 5.0}) == 0
               and prefill_read_delta({}, {}) == "na" and prefill_read_delta({}, {key: 1.0}) == "na")

    def reply(words, margin=0.5):
        return {"idx": 1, "prompt_tokens": 30, "tokens": [
            {"token": w, "logprob": -0.1, "top2": [[w, -0.1], ["z", -0.1 - margin]]} for w in words]}

    eq_ok = compare_replies([reply("ab")], [reply("ab")]) == 0
    eq_ok = eq_ok and compare_replies([reply("ab", 0.5)], [reply("ac")]) == 0
    eq_ok = eq_ok and compare_replies([reply("ab", 3.0)], [reply("ac")]) == 1
    eq_ok = eq_ok and compare_replies([reply("a")], [reply("ab")]) == 1  # no reference margin
    wrong = reply("ab")
    wrong["tokens"][1]["token"] = "q"  # positive control: emitted token is not top2[0]
    eq_ok = eq_ok and logprobs_sane([reply("ab")]) == (2, True) and logprobs_sane([wrong]) == (2, False)
    say(f"SELFTEST prefill_read ok={int(read_ok)}")
    say(f"SELFTEST eq ok={int(eq_ok)}")
    return read_ok and eq_ok


def selftest_stage():
    """Stage row: kept, both rejections, decode ratio and the latest row per label."""
    def row(label, ttft, tps, perf, ts="t1"):
        return {"label": label, "ts": ts, "note": "", "derived": {"vram_hit_rate": 0.5},
                "recipe": {"argv": ["bin", "--gguf", "m", "--port", "1", "--no-mtp"], "env": {},
                           **({"perf_case": "4K"} if perf else {})},
                "speed": {"median_ttft_s": ttft, "median_decode_tps": tps}}

    def history(ttft_new=4.0, short_tps=30.0, tps_new=30.0):
        rows = []
        for b in (1, 2):
            rows += [row(f"x-b{b}", 9.0, tps_new, True), row(f"r-b{b}", 9.0, 30.0, True),
                     row(f"sx-b{b}", ttft_new, short_tps, False), row(f"sr-b{b}", 8.0, 30.0, False)]
        return rows

    def run(hist, best_ttft=8.0):
        seed = [{"label": "s0", "kept": True, "mean_tps": 30.0, "ttft_s": [best_ttft, best_ttft]}]
        return stage_row(hist, seed, "x", "r", "sx", "sr")

    kept_row, used, fig = run(history())
    ok = kept_row["kept"] and kept_row["best_tps_after"] == 30.0 and len(used) == 8
    ok = ok and kept_row["args"] == ["--no-mtp"] and fig["short_ratio"] == 1.0
    ok = ok and not run(history(ttft_new=7.9))[0]["kept"]  # twin gain 1.25%
    ok = ok and not run(history(), best_ttft=4.0)[0]["kept"]  # no gain over the best stage
    ok = ok and not run(history(tps_new=29.0))[0]["kept"]  # 4K decode ratio 0.967
    ok = ok and run(history(short_tps=29.1))[2]["short_ratio"] < MIN_DECODE_RATIO
    _, used, fig = run(history() + [row("sx-b1", 6.0, 30.0, False, ts="t2")])
    ok = ok and fig["short_ttft_new"] == 5.0 and [r["ts"] for r in used if r["label"] == "sx-b1"] == ["t2"]
    # The file path: seed copied, row appended, exit 1 on a low short decode ratio.
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        paths = {n: os.path.join(tmp, n) for n in ("history", "stages", "seed")}
        with open(paths["seed"], "w", encoding="utf-8") as f:
            json.dump([{"label": "s0", "kept": True, "mean_tps": 30.0, "ttft_s": [8.0]}], f)
        for short_tps, code in ((30.0, 0), (29.1, 1)):
            with open(paths["history"], "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in history(short_tps=short_tps))
            args = argparse.Namespace(**paths, label="x", ref_label="r", short_label="sx", short_ref_label="sr")
            ok = stage(args) == code and ok
        with open(paths["stages"], encoding="utf-8") as f:
            ok = ok and [s["label"] for s in json.load(f)] == ["s0", "x", "x"]
    say(f"SELFTEST stage ok={int(ok)}")
    return ok


def selftest():
    require = list(REQUIRED)
    text = SELFTEST_METRICS
    values, _ = parse_metrics(text)
    ok = run_checks(values, SELFTEST_LOG, require)
    ssd_read_s = values.get("laiath_moe_tier_ssd_read_seconds_total")
    ok = ok and ssd_read_s == 2.5 and values.get(series(HIST + "_bucket", le="16")) == 6
    # Positive control: one wrong series must fail the checks.
    say("SELFTEST control: the next block must report a mismatch")
    wrong, _ = parse_metrics(text.replace('source="host"} 20\n', 'source="host"} 21\n'))
    ok = not run_checks(wrong, SELFTEST_LOG, require) and ok
    # Launch argv: laiath-api takes the model as --gguf; --port is added once.
    argv = server_argv("bin", "m.gguf", ["--port", "9000", "--no-mtp"], 8080)
    argv_ok = argv == ["bin", "--gguf", "m.gguf", "--port", "9000", "--no-mtp"]
    argv_ok = argv_ok and server_argv("bin", "m.gguf", [], 8080)[-2:] == ["--port", "8080"]
    say(f"SELFTEST argv ok={int(argv_ok)}")
    ok = ok and argv_ok
    # A 200 reply whose stream ended with finish_reason "error" is not a completed reply.
    finish_ok = (reply_completed({"http": 200, "finish": "length"})
                 and reply_completed({"http": 200, "finish": "stop"})
                 and not reply_completed({"http": 200, "finish": "error"})
                 and not reply_completed({"http": 200, "finish": None}))
    say(f"SELFTEST finish ok={int(finish_ok)}")
    ok = ok and finish_ok
    # Perf-case request: the one prompt, thinking off, radix off.
    def perf_body_ok(body):
        return (body["messages"] == [{"role": "user", "content": "p"}] and body["max_tokens"] == 1024
                and body["temperature"] == 0 and body.get("thinking") is False
                and body.get("extras") == {"engine.disable_radix": "true"})

    body_ok = perf_body_ok(request_body("m", "p", 1024, perf=True))
    body_ok = body_ok and not perf_body_ok(request_body("m", "p", 1024))  # positive control
    say(f"SELFTEST perf_body ok={int(body_ok)}")
    ok = ok and body_ok
    # Aggregate speed: 200 tokens in 5 s is 40, not the 62.5 mean of the per-request speeds.
    timed = [{"completion_tokens": 101, "decode_s": 1.0}, {"completion_tokens": 101, "decode_s": 4.0}]
    agg_ok = agg_decode_tps(timed) == 40.0 and agg_decode_tps(timed) != 62.5
    agg_ok = agg_ok and agg_decode_tps(timed[:1]) != 40.0  # positive control
    say(f"SELFTEST agg ok={int(agg_ok)}")
    ok = ok and agg_ok
    # The history file grows by one line per append.
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = os.path.join(tmp, "h.jsonl")
        args = argparse.Namespace(label="selftest", note="", git_sha=None)
        requests = [{"prompt_idx": 1, "completion_tokens": 10, "ttft_s": 1.0, "decode_tps": 20.0}]
        key = series("laiath_moe_tier_lookups_total", source="vram")
        rec = build_record(args, {}, requests, {key: 40.0}, values,
                           {"laiath_moe_tier_lookups_total": "counter"})
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        ok = ok and rec["delta"][key] == 60 and rec["derived"]["page_ins_per_token"] == 3.0
    ok = selftest_eq() and ok
    ok = selftest_stage() and ok
    say(f"SELFTEST ok={int(ok)}")
    return 0 if ok else 1


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080", help="server to attach to")
    p.add_argument("--launch", action="store_true", help="start the server and stop it afterwards")
    p.add_argument("--bin", help="laiath-api binary (--launch)")
    p.add_argument("--gguf", help="model file (--launch)")
    p.add_argument("--server-arg", action="append", default=[], help="extra server argument, repeatable")
    p.add_argument("--server-log", help="server log: written with --launch, read by --check")
    p.add_argument("--history", help="JSONL history file, appended to")
    p.add_argument("--label", help="name of this iteration")
    p.add_argument("--note", default="")
    p.add_argument("--git-sha")
    p.add_argument("--max-tokens", type=int, help="default 256, with --perf-case 1024")
    p.add_argument("--perf-case", help="measure one prompts.json case, e.g. 4K")
    p.add_argument("--prompts-json", default=PROMPTS_JSON, help="prompt file of --perf-case")
    p.add_argument("--reps", type=int, default=3, help="measured requests with --perf-case")
    p.add_argument("--check", action="store_true", help="compare the series with the server log")
    p.add_argument("--require", default="tiers,paging,bubble",
                   help="metric families --check requires: " + ",".join(REQUIRED))
    p.add_argument("--min-decode-tps", type=float)
    eq = p.add_mutually_exclusive_group()
    eq.add_argument("--replies-out", help="write the greedy EQ replies to this file")
    eq.add_argument("--compare-replies", help="compare the greedy EQ replies with this file")
    p.add_argument("--stage", action="store_true", help="append a stage row from history rows; no server")
    p.add_argument("--stages", help="stage table (--stage)")
    p.add_argument("--seed", help="copied to --stages first when that is absent")
    p.add_argument("--ref-label", help="label prefix of the reference perf-case rows")
    p.add_argument("--short-label", help="label prefix of the short-prompt rows")
    p.add_argument("--short-ref-label", help="label prefix of the reference short-prompt rows")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args(argv)
    args.require = [f for f in args.require.split(",") if f]
    if args.max_tokens is None:
        args.max_tokens = 1024 if args.perf_case else 256
    if args.selftest:
        return args
    if unknown := [f for f in args.require if f not in REQUIRED]:
        p.error(f"unknown --require family: {','.join(unknown)}")
    if not args.history or not args.label:
        p.error("--history and --label are required")
    if args.stage:
        if not (args.stages and args.ref_label and args.short_label and args.short_ref_label):
            p.error("--stage needs --stages, --ref-label, --short-label and --short-ref-label")
        if args.launch:
            p.error("--stage takes no --launch")
        return args
    if args.reps < 1:
        p.error("--reps must be at least 1")
    if args.launch and not (args.bin and args.gguf and args.server_log):
        p.error("--launch needs --bin, --gguf and --server-log")
    if args.check and not args.server_log:
        p.error("--check needs --server-log")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    # A terminated recorder still stops the server it started.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        if args.stage:
            return stage(args)
        return record(args)
    except (OSError, RuntimeError, KeyError, ValueError) as err:
        say(f"ERROR {type(err).__name__}: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
