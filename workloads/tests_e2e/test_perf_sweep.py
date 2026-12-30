# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf sweep: context-length scaling benchmark (1K-64K).

Cases 1K/2K/4K/8K/16K/32K run under Radix+MTP (bf16 KV).
Case 64K runs under Radix+MTP+TQ (turboquant_k3v4 KV).

Each case uses per_wl_restart for cold-start isolation.
Prompts are pre-generated synthetic Python code from perf-sweep/prompts.json.

Metrics captured: TTFT, decode TPS, MTP accept rate, prefill/decode time.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import json
import os
import sys
import time
from pathlib import Path

import pytest
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROMPTS_FILE = HERE.parent / "perf-sweep" / "prompts.json"
MAX_TOKENS = 1024

# ADR-007 §2.1 — the operative peak is the MEASURED device_bandwidth_probe
# result (97.8 GB/s), not the 135 GB/s platform spec. Stored explicitly next
# to every derived metric because the same throughput reads as 70% against
# 97.8 and 51% against 135.
DECODE_BW_PEAK_GBPS = 97.8
# ADR-007 §2.3 — the AR-stage acceptance bar.
DECODE_BW_UTIL_GATE_PCT = 70.0

import quality_capture  # noqa: E402

CASES_BF16 = [
    ("1K", 1000, 2048),
    ("2K", 2000, 3072),
    ("4K", 4000, 5120),
    ("8K", 8000, 10240),
    ("16K", 16000, 19456),
    ("32K", 32000, 37888),
]

CASES_TQ = [
    ("64K", 64000, 74752),
]

# Gemma 4 26B-A4B-it sweep (1K-8K). Stops at 8K because the model is bigger
# (~16 GB weights vs Qwen 3.6's ~12 GB) so the 16K/32K context budget
# squeezes UMA on Arc 140V; we leave longer-context cases as a follow-up
# once the prefill_from_pos bubble work in #41 closes the gap.
# max_ctx mirrors the BF16 sweep's `target + 1024 + ~hidden` budget per case.
CASES_GEMMA4 = [
    ("1K", 1000, 2048),
    ("2K", 2000, 3072),
    ("4K", 4000, 5120),
    ("8K", 8000, 10240),
]

CASES_PRUNEDV2 = [
    ("8K", 8000, 10240),
    ("32K", 32000, 37888),
    ("64K", 64000, 74752),
]

# Qwen3.8-27B dense-FFN GDN hybrid (ADR-007), AR-only / --no-mtp. 1K case is a
# fast diagnostic bridge (added during the decode-perf fix investigation) to
# sanity-check the fix at a much cheaper context length before the full 32K
# run; target_tokens=1000 matches prompts.json's existing "1K" entry; max_ctx
# 2048 = ~1000 prompt + 1024 output + headroom. 32K case: max_ctx 37888 =
# 32000 prompt + 1024 output + headroom, matching the incumbent BF16 32K
# budget.
CASES_QWEN38 = [
    ("1K", 1000, 2048),
    ("32K", 32000, 37888),
]

# Ternary-Bonsai-2.5-27B (PTQ1_0) AR-only sweep, 4K and 8K only. max_ctx is a
# prompt-UID component only; the SERVER's --max-ctx (10240) comes from the
# PTQ1_0-PERF-BONSAI27B ci-profile.
CASES_BONSAI27B = [
    ("4K", 4000, 5120),
    ("8K", 8000, 10240),
]

# MiniCPM-V-4.7-35B-A3B text-only AR sweep (GDN/FA hybrid, --no-mtp, no
# speculative decode). six-point ladder (1K/2K/4K/8K/16K/32K): 1K is the cheap rung,
# 8K is the first multi-chunk prefill point, 32K is the long-context ceiling (21.17 GB
# resident weights vs the Qwen3.6-35B-A3B incumbent's ~12 GB). max_ctx values
# here are a prompt-UID component only -- the SERVER's --max-ctx (37888)
# comes from the Q4_K_M-PERF-MINICPM-V47-35B-A3B ci-profile (same pattern as
# CASES_DFLASH2's note above).
CASES_MINICPM = [
    ("1K", 1000, 2048),
    ("2K", 2000, 3072),
    ("4K", 4000, 5120),
    ("8K", 8000, 10240),
    ("16K", 16000, 19456),
    ("32K", 32000, 37888),
]

# Qwen3.8-27B DFlash2 speculative-decode sweep (ADR-009 + ADR-016). Full
# 1K-32K ladder: ADR-016's memory work (Changes 0/1/2/4) made 32K fit for the
# first time (peak 24044.9 MB / 26031 MB budget, 2 runs byte-identical,
# ADR-016 §"Post-fix verification"). max_ctx values mirror CASES_BF16 and are
# prompt-UID components only -- the SERVER's --max-ctx (40960) comes from the
# Q4_K_M-PERF-QWEN38-27B-DFLASH2-SWEEP ci-profile.
CASES_DFLASH2 = [
    ("1K", 1000, 2048),
    ("2K", 2000, 3072),
    ("4K", 4000, 5120),
    ("8K", 8000, 10240),
    ("16K", 16000, 19456),
    ("32K", 32000, 37888),
]


def _load_prompts():
    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def perf_report_dir(tmp_path_factory):
    d = os.environ.get("LAIATH_WL_REPORT_DIR")
    if d:
        p = Path(d)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return tmp_path_factory.mktemp("perf_sweep_reports")


# ---------------------------------------------------------------------------
# Warm-controlled protocol (separates warmed-TTFT from un-throttled decode TPS)
#
# Per case, 4 phases against ONE running server:
#   1. WARMUP prefill+decode (disable_radix) — warm JIT/kernels, no radix insert.
#   2. MEASURED COLD prefill (disable_radix) — a genuine radix-MISS 4096-chunk
#      prefill at the target length; this phase's server_ttft_ms is the
#      "warmed-up cold TTFT" (kernels hot, radix cold).
#   3. SLEEP cooldown (default 60s) — let the GPU frequency recover from any
#      power-cap throttle accumulated during prefill, so the next decode runs
#      at full clock.
#   4. RADIX-HIT MTP decode — same prompt; radix now hits (prefill skipped),
#      so the timed work is decode only; this phase's decode_tps is the
#      "un-throttled decode TPS".
#
# Run via: pytest -k warmctl  (opt-in; not part of the default Nightly sweep).
# Tunables: LAIATH_PERF_COOLDOWN_S (default 60), LAIATH_PERF_WARMCTL_MAXTOK.
# ---------------------------------------------------------------------------

def _now_hhmmss():
    return datetime.datetime.now().strftime("%H:%M:%S")


def _truthy_extra():
    return {"engine.disable_radix": "true"}


def _post_messages(sess, url, model_id, messages, max_tokens, extras=None):
    body = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        # Perf-sweep policy: disable reasoning unless a case explicitly needs it.
        # On thinking-capable arches (qwen35moe/qwen35) LAIATH's session default
        # now defers to the chat template (issue #1402 C3), whose Qwen3.x default
        # is thinking-ON -- leaving it unset would let reasoning inflate the
        # decode-token count and contaminate TTFT/decode-TPS. `false`
        # (Thinking::Off) is a harmless no-op on non-thinking arches (Gemma4);
        # the 422 gate only fires for On/Budget, never Off. Top-level `thinking`
        # is the honored field.
        "thinking": False,
    }
    if extras:
        body["extras"] = extras
    start = time.time()
    resp = sess.post(f"{url}/v1/chat/completions", json=body, timeout=1800)
    elapsed = time.time() - start
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:500]}"
    data = resp.json()
    laiath = data.get("laiath_metrics", {})
    feats = laiath.get("features", {})
    if isinstance(feats, str):
        feats = json.loads(feats)
    return data, laiath, feats, elapsed


def _post_chat(sess, url, model_id, prompt_content, max_tokens, extras=None):
    return _post_messages(sess, url, model_id,
                          [{"role": "user", "content": prompt_content}],
                          max_tokens, extras=extras)


def _freq_fields(feats):
    # GPU-frequency telemetry is nested under laiath_metrics.features
    # (ABI v0.10), NOT at the top level of laiath_metrics — pass the
    # `feats` dict (4th element of _post_messages), not the metrics dict.
    return {
        "peak_gpu_freq_mhz": feats.get("peak_gpu_freq_mhz"),
        "min_gpu_freq_mhz": feats.get("min_gpu_freq_mhz"),
        "gpu_freq_throttle_mask": feats.get("gpu_freq_throttle_mask"),
        "gpu_freq_buckets": feats.get("gpu_freq_buckets"),
    }


def _avg_freq_mhz(freq):
    """Midpoint of (min,peak) per-request freq window as a coarse 'was it
    throttled' signal. Returns None if sysman freq wasn't captured."""
    pk, mn = freq.get("peak_gpu_freq_mhz"), freq.get("min_gpu_freq_mhz")
    if pk is None and mn is None:
        return None
    vals = [v for v in (pk, mn) if v is not None]
    return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------------------
# Qwen3.8-27B DFlash2 continuous-batching + radix (N=4 concurrent sessions)
# ---------------------------------------------------------------------------
#
# Fires N=4 concurrent sessions against the same "1K" perf-sweep prompt
# (server launched via Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX: --max-concurrent 4
# --dflash2-cobatch-width 4 --dflash2-radix). This exercises the real MxN
# batched draft/verify path, which the single-session DFlash2 tests above
# (--max-concurrent 1) cannot reach.
_DFLASH2_CB4_LABEL = "1K"
_DFLASH2_CB4_TARGET_TOKENS = 1000
_DFLASH2_CB4_MAX_CTX = 2048
_DFLASH2_CB4_N_SESSIONS = 4
_DFLASH2_CB4_MAX_TOKENS = 1024

# Threshold calibration (2026-08-31/09-01, AI BOX, PTL): 2 independent
# runs of N=4 concurrent 1K-prompt sessions under
# --max-concurrent 4 --dflash2-cobatch-width 4 --dflash2-radix --max-ctx 2048
# --gdn-snapshot-slots 10 --pool-cushion 2, decode_sys_tps 55.39 / 54.96 tok/s
# (min=54.96), mean_accept_len=6.542 both runs. Floor set ~13% below the
# observed minimum (mirrors test_dflash2_accept_guard_qwen38's ~10-15% margin
# convention). The AI BOX has MORE memory than the reference runner
# (same hardware family) -- expected headroom is >=, not <, so this floor should transfer,
# but recalibrate from a real measurement if it flakes on tps only
# (same caveat as the accept-guard test above).
_DFLASH2_CB4_DECODE_SYS_TPS_FLOOR = 48.0
_DFLASH2_CB4_MEAN_ACCEPT_LEN_FLOOR = 6.0


@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M3-batching', 'M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX')
@pytest.mark.platform('ptl-64g')
def test_perf_sweep_qwen38_dflash2_cb4_radix(base_url, perf_report_dir):
    # Server launched via the Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX
    # ci-profile (--max-concurrent 4 --dflash2-cobatch-width 4 --dflash2-radix
    # --max-ctx 2048 --gdn-snapshot-slots 10 --pool-cushion 2). Fires
    # _DFLASH2_CB4_N_SESSIONS concurrent requests against the "1K" perf-sweep
    # prompt (each session's prompt prefixed with its own session id so no
    # accidental cross-session radix-prefix reuse skews the measurement) and
    # asserts an aggregate decode-sys-tps floor + a mean_accept_len floor.
    #
    # decode-sys-tps formula (validated this session, see
    # Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX.json's `_comment`):
    #   decode_start_i = t_recv_i - decode_ms_i / 1000
    #   decode_end_i   = t_recv_i
    #   decode_sys_tps = sum(completion_tokens across all N sessions) /
    #                    (max(decode_end) - min(decode_start))
    # NOT sum(per-session decode_tps) -- that double-counts overlapping GPU
    # time and overstates the result (confirmed this session).
    prompts = _load_prompts()
    base = prompts[_DFLASH2_CB4_LABEL]["content"]

    sess = requests.Session()
    sess.trust_env = False
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]

    r = sess.get(f"{url}/ready", timeout=30)
    assert r.ok and r.json().get("ready"), f"server not ready: {r.text}"
    model_id = sess.get(f"{url}/v1/models", timeout=10).json()["data"][0]["id"]

    def one(i: int) -> dict:
        prompt = (
            f"[session {i}] // warmctl-B {_DFLASH2_CB4_LABEL} "
            f"uid-{_DFLASH2_CB4_MAX_CTX}-{_DFLASH2_CB4_TARGET_TOKENS} MEASURE\n" + base
        )
        body = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": _DFLASH2_CB4_MAX_TOKENS,
            "temperature": 0.0,
            "stream": False,
            "thinking": False,
        }
        t_send = time.time()
        resp = sess.post(f"{url}/v1/chat/completions", json=body, timeout=1800)
        t_recv = time.time()
        assert resp.status_code == 200, f"session {i}: HTTP {resp.status_code}: {resp.text[:500]}"
        data = resp.json()
        laiath = data.get("laiath_metrics", {})
        feats = laiath.get("features", {})
        if isinstance(feats, str):
            feats = json.loads(feats)
        cycles = feats.get("m5_cycles", 0) or 0
        accepted = feats.get("m5_mtp_accepted", 0) or 0
        decode_ms = laiath.get("decode_ms", 0) or 0
        return {
            "session": i,
            "t_recv": t_recv,
            "decode_start": t_recv - decode_ms / 1000.0,
            "decode_end": t_recv,
            "completion_tokens": data.get("usage", {}).get("completion_tokens", 0),
            "finish_reason": data["choices"][0].get("finish_reason"),
            "mean_accept_len": ((accepted + cycles) / cycles) if cycles else None,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=_DFLASH2_CB4_N_SESSIONS) as pool:
        rows = list(pool.map(one, range(_DFLASH2_CB4_N_SESSIONS)))

    total_completion_tokens = sum(row["completion_tokens"] for row in rows)
    decode_span_s = max(row["decode_end"] for row in rows) - min(row["decode_start"] for row in rows)
    decode_sys_tps = (total_completion_tokens / decode_span_s) if decode_span_s > 0 else 0.0
    accept_lens = [row["mean_accept_len"] for row in rows if row["mean_accept_len"] is not None]
    mean_accept_len = (sum(accept_lens) / len(accept_lens)) if accept_lens else 0.0

    print(
        f"[dflash2-cb4-radix] n={_DFLASH2_CB4_N_SESSIONS} "
        f"total_completion_tokens={total_completion_tokens} decode_span_s={decode_span_s:.2f} "
        f"decode_sys_tps={decode_sys_tps:.3f} mean_accept_len={mean_accept_len:.3f}",
        flush=True,
    )
    for row in rows:
        print(f"  session {row['session']}: completion_tokens={row['completion_tokens']} "
              f"finish_reason={row['finish_reason']} mean_accept_len={row['mean_accept_len']}", flush=True)

    if perf_report_dir:
        out_path = perf_report_dir / f"perf-sweep-{_DFLASH2_CB4_LABEL.lower()}_qwen38_dflash2_cb4_radix.json"
        out_path.write_text(json.dumps({
            "label": _DFLASH2_CB4_LABEL,
            "n": _DFLASH2_CB4_N_SESSIONS,
            "max_tokens": _DFLASH2_CB4_MAX_TOKENS,
            "decode_span_s": decode_span_s,
            "total_completion_tokens": total_completion_tokens,
            "decode_sys_tps": decode_sys_tps,
            "mean_accept_len": mean_accept_len,
            "sessions": rows,
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    for row in rows:
        assert row["finish_reason"] in ("stop", "length"), (
            f"session {row['session']}: finish_reason={row['finish_reason']!r} "
            f"(expected 'stop' or 'length', not an error)")

    # Floor is ~13% below the observed minimum of 2 independent AI BOX runs
    # (54.96 tok/s) -- see the module-level constant's comment for the full
    # calibration record.
    assert decode_sys_tps >= _DFLASH2_CB4_DECODE_SYS_TPS_FLOOR, (
        f"decode_sys_tps {decode_sys_tps:.3f} < {_DFLASH2_CB4_DECODE_SYS_TPS_FLOOR} floor "
        f"(observed min 54.96 tok/s on AI BOX (PTL) across 2 runs; "
        f"~13% headroom for cross-machine variance) -- DFlash2's N=4 "
        f"continuous-batching path may have regressed.")
    assert mean_accept_len >= _DFLASH2_CB4_MEAN_ACCEPT_LEN_FLOOR, (
        f"mean_accept_len {mean_accept_len:.3f} < {_DFLASH2_CB4_MEAN_ACCEPT_LEN_FLOOR} floor "
        f"(observed 6.542 on AI BOX, both runs) -- DFlash2's batched "
        f"draft/verify accept path may have regressed.")


def _draft_window_rung(pb_tok, window, chunk=4096):
    """Largest chunk-end radix rung a draft-window-capped route can reuse for a
    `pb_tok`-token prompt, or 0 when there is none.

    The DFlash2 solo route (`state.rs` `run_dflash2_speculative_qwen_inner`,
    `dflash2_snap_pos_matched_cap`) caps its prefix match at
    `pb_tok - (window - 1)` so the draft's sliding window is re-read fresh, and
    reuses only chunk-end GDN rungs (multiples of the 4096 prefill chunk).
    Example: 10199 tokens, window 2048 -> cap 8152 -> rung 4096; a 2-chunk
    prompt below 6143 tokens has no rung (cap < 4096) and stays a cold prefill.
    """
    cap = min(pb_tok - 1, pb_tok - (window - 1))
    return (cap // chunk) * chunk if cap >= chunk else 0


def _run_perf_case_warmctl(base_url, label, kv_dtype, max_ctx, target_tokens, report_dir,
                           report_variant="", radix_capable=True, radix_draft_window=None):
    """5-phase warm-controlled perf protocol (one running server per case;
    run-ci-local restarts + clears KV between cases via per_wl_restart).

    `radix_capable=False` for engine paths that bypass the radix prefix
    cache entirely (DSpark) — Phase 5 is then a second cold prefill, so
    `decode_tps_unthrottled` is NOT clock-recovered and equals a second
    throttled sample.

    `radix_draft_window=<w>` for routes that serve radix with the prefix match
    capped at `prompt_len - (w - 1)` (DFlash2 at --max-concurrent 1: radix is
    on by default for a Qwen3.8-27B target when it fits device memory, see
    docs/features/dflash-speculative-decoding.md "Radix (default on)").
    Phase 5 then radix-hits only when a chunk-end rung lies at or below that
    cap (`_draft_window_rung`), else it is a second cold prefill.

    `report_variant` disambiguates the output filename when MULTIPLE sweep
    families run against the same `report_dir` with overlapping `label`s. The
    report stem is `perf-sweep-{label}{report_variant}{_tq?}.json`. Qwen's
    bf16/tq sweeps pass "" → canonical `perf-sweep-1k.json` … (UNCHANGED, so
    downstream Qwen consumers / baselines are untouched). The Gemma 4 sweeps
    pass a distinct suffix (`_gemma4`, `_gemma4_mtp`) so they no longer
    overwrite Qwen's 1K-8K reports (the prior collision: same filename, last
    writer — Gemma — wins; see the empty `_tq`-only disambiguation before).

    Phase 1  JIT WARMUP — SMALL fixed prefill (~1 chunk, the 1K prompt) just to
                          compile the length-independent SYCL/ESIMD kernel set.
                          TTFT is NOT recorded (it would mix one-time JIT compile
                          with prefill). Tiny decode keeps it cheap + avoids
                          heating the core.
    Phase 2  REST 20s   — let the core ease off any warmup heat.
    Phase 3  WARM TTFT  — prompt_B (DISTINCT prefix, radix-MISS, JIT now hot):
             + throttled TPS    full cold prefill → ttft_warm (the HEADLINE TTFT); the
                          decode right after the heavy prefill → decode_tps_throttled
                          (throttled).
    Phase 4  REST       — cool the core so the clock recovers
                          (LAIATH_PERF_COOLDOWN_S, default 30s).
    Phase 5  unthrottled TPS  — prompt_B AGAIN (IDENTICAL → radix-HIT, only the LAST
                          CHUNK replayed). Uses the per-request flag
                          engine.radix_fullprompt_hit (relaxes #588 so an
                          identical full prompt reuses the cached snapshot).
                          Light residual prefill (≤1 chunk) vs Phase-3's full cold
                          prefill → decode runs near the recovered clock →
                          decode_tps_unthrottled (unthrottled). Default 1 sample
                          (LAIATH_PERF_HIT_RUNS); raise for jitter-robust median.

    Same generation task in Phase 3 and 5 (identical prompt_B) → the ONLY
    difference is GPU clock (throttled vs recovered), so the decode_tps delta
    isolates the frequency effect. Output need not be bit-exact (#588 / issue
    #619) — irrelevant for TTFT/TPS measurement.
    """
    cooldown_s    = int(os.environ.get("LAIATH_PERF_COOLDOWN_S", "30"))
    warmup_rest_s = int(os.environ.get("LAIATH_PERF_WARMUP_REST_S", "20"))
    decode_tok    = int(os.environ.get("LAIATH_PERF_WARMCTL_DECODE_TOK", str(MAX_TOKENS)))
    finalize_s    = float(os.environ.get("LAIATH_PERF_WARMCTL_FINALIZE_S", "2.0"))
    prompts = _load_prompts()
    base = prompts[label]["content"]
    # Phase-1 JIT warmup uses a TINY fixed prompt (~64 tokens, well under one
    # 4096-chunk) regardless of this case's length. The SYCL/ESIMD kernel set
    # compiled by JIT is length-independent (same GDN/FA/MoE kernels, just more
    # chunks at longer lengths), so one tiny prefill fully absorbs the one-time
    # JIT compile. Keeping the warmup as SMALL as possible minimizes its heat so
    # Phase-3's full-length prefill runs on a maximally-cool core — this is what
    # lets ttft_warm match the historical full-clock baseline (e.g. 32K ≈ 31s,
    # which we reproduced with a 64-tok warmup; a larger 1K warmup left the core
    # warm enough to throttle the 32K prefill to ~37-39s). The warmup prefix
    # differs from prompt_B so Phase-3 stays a genuine radix-MISS.
    warmup_text = ("Summarize the benefits of unit testing in one sentence. "
                   "Keep it concise and clear for a software engineering audience.")
    prompt_warmup = f"// warmctl-WARMUP {label} uid-{max_ctx}-{target_tokens} JITWARMUP\n" + warmup_text
    # prompt_B carries a distinct prefix + case label so Phase-3 is a genuine
    # radix-MISS (no cross-case / cross-phase prefix sharing).
    prompt_B = f"// warmctl-B {label} uid-{max_ctx}-{target_tokens} MEASURE\n" + base

    sess = requests.Session()
    sess.trust_env = False
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]

    r = sess.get(f"{url}/ready", timeout=30)
    assert r.ok and r.json().get("ready"), f"server not ready: {r.text}"
    model_id = sess.get(f"{url}/v1/models", timeout=10).json()["data"][0]["id"]

    # Arm the GPU frequency sampler. LAIATH_SYSMAN=1 at server boot already
    # enables it; POST /enable is the idempotent runtime fallback when the env
    # wasn't set. Per-request freq then lands in laiath_metrics.features.* (read
    # via _freq_fields(feats)). We do NOT gate pass/fail on freq (it's null on
    # boxes without working L0 sysman) — it's recorded as evidence only.
    try:
        en = sess.post(f"{url}/v1/admin/sysman/enable", timeout=15)
        sysman_enabled = bool(en.ok and en.json().get("enabled"))
    except Exception:
        sysman_enabled = False

    def msgs(p):
        return [{"role": "user", "content": p}]

    # ── Phase 1: JIT WARMUP (small fixed prefill; NOT a measured TTFT) ──
    # A single ~1-chunk prefill compiles the (length-independent) SYCL/ESIMD
    # kernel set. We deliberately do NOT record this as a TTFT number — the old
    # "cold-JIT TTFT" mixed one-time JIT compile with prefill and was not a
    # representative latency. After this warmup, Phase-3's prompt_B prefill is
    # JIT-hot, so ttft_warm is the headline TTFT. Tiny decode (8 tok) keeps the
    # warmup cheap and avoids heating the core.
    t1 = _now_hhmmss()
    print(f"[{t1}] [WARMUP] {label} small JIT-warmup prefill (~1 chunk, TTFT not recorded)...", flush=True)
    dW, mW, fW, eW = _post_messages(sess, url, model_id, msgs(prompt_warmup), 8)
    jit_warmup = {
        "ts": t1, "wall_s": round(eW, 1),
        "prefill_ms": mW.get("prefill_ms", 0),
        "prefill_chunk_count": fW.get("prefill_chunk_count"),
        "prompt_tokens": dW.get("usage", {}).get("prompt_tokens", 0),
        "note": "JIT warmup only — TTFT intentionally NOT measured (one-time "
                "kernel compile absorbed here so Phase-3 ttft_warm is clean)",
    }
    print(f"  [WARMUP] prefill={jit_warmup['prefill_ms']}ms chunks={jit_warmup['prefill_chunk_count']} "
          f"ptok={jit_warmup['prompt_tokens']} (JIT now hot)", flush=True)

    # ── Phase 2: REST 20s ──
    print(f"[{_now_hhmmss()}] [REST20] sleeping {warmup_rest_s}s...", flush=True)
    time.sleep(warmup_rest_s)

    # ── Phase 3: WARM TTFT + throttled TPS (prompt_B, radix-MISS, JIT hot) ──
    t3 = _now_hhmmss()
    print(f"[{t3}] [WARM] {label} prompt_B cold prefill (JIT hot) + throttled decode...", flush=True)
    dB, mB, fB, eB = _post_messages(sess, url, model_id, msgs(prompt_B), decode_tok)
    pb_tok = dB.get("usage", {}).get("prompt_tokens", 0)
    dr_thr = fB.get("m5_mtp_drafted", 0); ac_thr = fB.get("m5_mtp_accepted", 0)
    warm = {
        "ts": t3, "wall_s": round(eB, 1),
        "server_ttft_ms": mB.get("server_ttft_ms", 0),       # warmed-up cold TTFT (headline)
        "prefill_ms": mB.get("prefill_ms", 0),
        "prefill_chunk_count": fB.get("prefill_chunk_count"),
        "prompt_tokens": pb_tok,
        "m2_radix_hit": bool(fB.get("m2_radix_hit")),
        "decode_tps_throttled": mB.get("decode_tps", 0.0),   # throttled (decode right after heavy prefill)
        "decode_ms": mB.get("decode_ms", 0),
        "completion_tokens": dB.get("usage", {}).get("completion_tokens", 0),
        "mtp_drafted": dr_thr, "mtp_accepted": ac_thr,
        "mtp_accept_rate": (ac_thr / dr_thr) if dr_thr > 0 else None,
        "freq": _freq_fields(fB),
    }
    print(f"  [WARM] ttft_warm={warm['server_ttft_ms']}ms chunks={warm['prefill_chunk_count']} "
          f"radix={warm['m2_radix_hit']} decode_tps_throttled={warm['decode_tps_throttled']:.1f} "
          f"accept={warm['mtp_accept_rate']}", flush=True)

    # finalize: radix insert is async after the response completes.
    time.sleep(finalize_s)

    # ── Phase 4: REST (cool core, recover clock; LAIATH_PERF_COOLDOWN_S) ──
    print(f"[{_now_hhmmss()}] [REST-COOLDOWN] sleeping {cooldown_s}s to recover GPU clock...", flush=True)
    time.sleep(cooldown_s)

    # ── Phase 5: unthrottled TPS (prompt_B AGAIN, IDENTICAL → radix-HIT, LAST CHUNK replayed) ──
    # Default LAIATH_PERF_HIT_RUNS=1 (single sample). Measured run-to-run jitter
    # is small: <1% at 1K-4K, ~3-5% at 8K-64K — so one sample is representative.
    # Set LAIATH_PERF_HIT_RUNS>1 (each ≥LAIATH_PERF_HIT_REST_S apart, all
    # prompt_B) to collect multiple spaced samples and take the median headline
    # (max/min/all retained) when a more jitter-robust figure is wanted.
    #
    # #588 off-by-one fix (2026-06-05): a full-prompt radix-hit now forks the
    # largest HONEST page-aligned chunk-boundary snapshot (`snap_pos =
    # floor((prompt_len-1)/4096)*4096`) and REPLAYS THE LAST CHUNK
    # (≤4096 tokens) instead of a 1-token decode-kernel replay. This keeps the
    # reconstructed GDN recurrent state numerically aligned with cold prefill →
    # MTP accept rate matches cold (the previous 1-token replay corrupted GDN
    # state from L0 and collapsed accept ~20pp). Consequences for this phase:
    #   * matched ≈ floor((prompt_len-1)/4096)*4096  (NOT prompt_len)
    #   * hit_prefill_ms = last-chunk replay (a FRACTION of cold prefill, not
    #     near-zero): ~1/2 cold at 8K (2 chunks) down to ~1/16 at 64K. This
    #     residual chunk does re-prefill, so it re-heats the core somewhat — the
    #     per-phase freq fields below make that visible. It is still strictly
    #     LESS heating than Phase-3's full cold prefill, so Phase-5 can never be
    #     more throttled than the throttled baseline.
    #   * single-chunk cases have NO boundary < prompt_len → snap_pos=None →
    #     clean COLD prefill (radix_hit=False). For those Phase-5 measures
    #     cooled-clock cold decode, not a radix-hit.
    # engine.radix_fullprompt_hit relaxes #588 per-request (issue #619).
    #
    # 2026-06-08: `expect_hit` is derived from the ENGINE-REPORTED Phase-3
    # `prefill_chunk_count`, NOT a hardcoded ceil(pb_tok/4096). The prefill
    # chunk size is ARCH-DEPENDENT (qwen35moe=4096, gemma4=2048 — see
    # laiath_model::arches::default_prefill_chunk_size), so a 4096 constant
    # mis-predicts gemma4: a 2792-token (4K) gemma4 prompt genuinely prefills
    # in 2 chunks @2048 and DOES have an honest boundary at 2048, so it
    # correctly radix-hits — the old `ceil(2792/4096)=1 → expect cold` was a
    # false negative that failed gemma4_{ar,mtp}[4k]. Trust what the engine
    # actually did: ≥2 cold chunks ⇒ an interior boundary exists ⇒ expect hit.
    warm_chunks = warm.get("prefill_chunk_count")
    draft_rung = _draft_window_rung(pb_tok, radix_draft_window) if radix_draft_window else None
    if not radix_capable:
        # DSpark bypasses the radix prefix cache entirely, so Phase 5 is
        # always a clean cold prefill regardless of chunk count.
        expect_hit = False
    elif draft_rung is not None:
        # DFlash2 solo route: hit only when a chunk-end rung fits under the
        # draft-window cap (8K bucket: 2 chunks but no rung -> cold).
        expect_hit = draft_rung > 0 and (warm_chunks is None or warm_chunks >= 2)
    elif warm_chunks is not None and warm_chunks > 0:
        expect_hit = warm_chunks >= 2
    else:
        # Fallback when the engine didn't report a chunk count: assume the
        # conservative 4096 cadence (qwen default).
        expect_hit = (-(-pb_tok // 4096)) >= 2
    hit_runs = max(1, int(os.environ.get("LAIATH_PERF_HIT_RUNS", "1")))
    hit_rest_s = int(os.environ.get("LAIATH_PERF_HIT_REST_S", "30"))
    hit_samples = []
    for i in range(hit_runs):
        if i > 0:
            print(f"[{_now_hhmmss()}] [HIT] rest {hit_rest_s}s before sample {i + 1}/{hit_runs}...", flush=True)
            time.sleep(hit_rest_s)
        tH = _now_hhmmss()
        print(f"[{tH}] [HIT {i + 1}/{hit_runs}] {label} prompt_B identical resend "
              f"(radix-HIT last-chunk replay; expect_hit={expect_hit})...", flush=True)
        dH, mH, fH, eH = _post_messages(sess, url, model_id, msgs(prompt_B), decode_tok,
                                        extras={"engine.radix_fullprompt_hit": "true"})
        matched = fH.get("m2_radix_matched_tokens") or 0
        dr_un = fH.get("m5_mtp_drafted", 0); ac_un = fH.get("m5_mtp_accepted", 0)
        sample = {
            "run": i + 1, "ts": tH, "wall_s": round(eH, 1),
            "decode_tps_unthrottled": mH.get("decode_tps", 0.0),
            "decode_ms": mH.get("decode_ms", 0),
            "prefill_ms": mH.get("prefill_ms", 0),            # last-chunk replay (fraction of cold)
            "server_ttft_ms": mH.get("server_ttft_ms", 0),
            "decode_bytes_per_token": fH.get("decode_bytes_per_token"),
            "m2_radix_hit": bool(fH.get("m2_radix_hit")),
            "m2_radix_matched_tokens": matched,
            "radix_match_frac": (matched / pb_tok) if pb_tok else None,
            "completion_tokens": dH.get("usage", {}).get("completion_tokens", 0),
            "mtp_drafted": dr_un, "mtp_accepted": ac_un,
            "mtp_accept_rate": (ac_un / dr_un) if dr_un > 0 else None,
            "freq": _freq_fields(fH),
            # Phase-5 output text (for nightly quality capture, #618).
            "output_text": dH.get("choices", [{}])[0].get("message", {}).get("content", ""),
            "finish_reason": dH.get("choices", [{}])[0].get("finish_reason"),
        }
        hit_samples.append(sample)
        print(f"  [HIT {i + 1}/{hit_runs}] radix={sample['m2_radix_hit']} matched={matched}/{pb_tok} "
              f"hit_prefill_ms={sample['prefill_ms']} decode_tps={sample['decode_tps_unthrottled']:.1f} "
              f"accept={sample['mtp_accept_rate']} "
              f"freq={sample['freq'].get('min_gpu_freq_mhz')}-{sample['freq'].get('peak_gpu_freq_mhz')}MHz", flush=True)

    # Headline `hit` = the median-TPS sample (robust against jitter); keep the
    # peak and the full sample list for the un-throttled stability picture.
    _by_tps = sorted(hit_samples, key=lambda s: s["decode_tps_unthrottled"])
    hit = dict(_by_tps[len(_by_tps) // 2])  # median sample (copy)
    _tps_list = [s["decode_tps_unthrottled"] for s in hit_samples]
    hit["decode_tps_unthrottled_median"] = hit["decode_tps_unthrottled"]
    hit["decode_tps_unthrottled_max"] = max(_tps_list)
    hit["decode_tps_unthrottled_min"] = min(_tps_list)
    hit["decode_tps_unthrottled_all"] = _tps_list
    hit["n_runs"] = hit_runs
    hit["samples"] = hit_samples
    matched = hit["m2_radix_matched_tokens"]
    print(f"  [HIT] {hit_runs} samples tps={_tps_list} "
          f"(median={hit['decode_tps_unthrottled_median']:.1f} max={hit['decode_tps_unthrottled_max']:.1f})", flush=True)

    # ── Comparison: warm TTFT (headline) + decode throttled vs unthrottled ──
    tps_thr   = warm["decode_tps_throttled"]
    tps_unthr = hit["decode_tps_unthrottled"]
    comparison = {
        "ttft_warm_ms": warm["server_ttft_ms"],          # headline TTFT (JIT hot)
        "jit_warmup_prefill_ms": jit_warmup["prefill_ms"],  # Phase-1 warmup cost (incl JIT), NOT a TTFT
        "decode_tps_throttled": tps_thr,
        "decode_tps_unthrottled": tps_unthr,
        "decode_tps_gain_pct": ((tps_unthr - tps_thr) / tps_thr * 100.0) if tps_thr > 0 else None,
        "accept_throttled": warm["mtp_accept_rate"],
        "accept_unthrottled": hit["mtp_accept_rate"],
        "avg_freq_mhz_throttled": _avg_freq_mhz(warm["freq"]),
        "avg_freq_mhz_unthrottled": _avg_freq_mhz(hit["freq"]),
        "sysman_enabled": sysman_enabled,
        "hit_prefill_ms": hit["prefill_ms"],
        # Per-phase freq windows (min..peak MHz) so a low unthrottled TPS can be
        # attributed: same freq as throttled → it's accept/jitter, not throttle;
        # lower freq → the Phase-5 last-chunk replay (residual prefill) still
        # re-heated the core. None on boxes without working L0 sysman.
        "freq_throttled": warm["freq"],
        "freq_unthrottled": hit["freq"],
        # Residual-prefill fraction the radix-hit still paid (last-chunk replay).
        "hit_radix": hit["m2_radix_hit"],
        "hit_prefill_frac_of_warm": (hit["prefill_ms"] / warm["prefill_ms"])
                                    if warm["prefill_ms"] else None,
    }

    # ADR-007 §2.6 — bandwidth-roofline metrics. `decode_bytes_per_token` is
    # emitted by the engine on the Phase-5 feature trace; None when KV is not
    # bf16 (the linear byte formula does not hold for TurboQuant / OSCAR).
    _bpt = hit.get("decode_bytes_per_token")
    comparison["decode_bytes_per_token"] = _bpt
    comparison["decode_bw_peak_gbps"] = DECODE_BW_PEAK_GBPS
    if _bpt:
        _eff = _bpt * tps_unthr / 1e9
        comparison["decode_effective_bw_gbps"] = _eff
        comparison["decode_bw_util_pct"] = _eff / DECODE_BW_PEAK_GBPS * 100.0
    else:
        comparison["decode_effective_bw_gbps"] = None
        comparison["decode_bw_util_pct"] = None

    result = {
        "label": label,
        "kv_dtype": kv_dtype,
        "max_ctx": max_ctx,
        "target_tokens": target_tokens,
        "protocol": "warmctl-v6 (identical prompt_B radix-hit via per-request "
                    "engine.radix_fullprompt_hit, #588 honest-snapshot last-chunk "
                    "replay): P1 small-JIT-warmup (TTFT not measured) -> "
                    "REST(warmup) -> P3 warm-cold(B)+throttled-decode -> "
                    "REST(cooldown) -> P5 radix-hit(B) last-chunk-replay+"
                    "unthrottled-decode (xN runs)",
        "cooldown_s": cooldown_s,
        "warmup_rest_s": warmup_rest_s,
        "decode_tokens": decode_tok,
        "sysman_enabled": sysman_enabled,
        "phase1_jit_warmup": jit_warmup,
        "phase3_warm": warm,
        "phase5_radix_hit": hit,
        "comparison": comparison,
    }

    _frac = comparison["hit_prefill_frac_of_warm"]
    _frac_str = f" ({_frac:.0%} of warm)" if _frac is not None else ""
    # `decode_tps_gain_pct` is None when `tps_thr <= 0` (degenerate run with
    # zero throttled decode tokens). The summary printer still needs to be
    # formattable in that case so the assertion errors that follow can fire
    # — without this guard the `:.1f` raises TypeError before any
    # assertion runs.
    _gain = comparison["decode_tps_gain_pct"]
    _gain_str = f"{_gain:.1f}%" if _gain is not None else "n/a"
    print(
        f"\n[warmctl {label}] SUMMARY  "
        f"TTFT warm={warm['server_ttft_ms']}ms (JIT hot; warmup prefill="
        f"{jit_warmup['prefill_ms']}ms not counted) "
        f"(chunks {warm['prefill_chunk_count']}, prompt={pb_tok})  |  "
        f"decode throttled={tps_thr:.1f} -> unthrottled={tps_unthr:.1f} tok/s "
        f"({_gain_str})  |  "
        f"hit_prefill={hit['prefill_ms']}ms{_frac_str} "
        f"radix_hit={hit['m2_radix_hit']} matched={matched}/{pb_tok}  |  "
        f"accept thr={warm['mtp_accept_rate']} unthr={hit['mtp_accept_rate']}  |  "
        f"freq P3={warm['freq'].get('min_gpu_freq_mhz')}-{warm['freq'].get('peak_gpu_freq_mhz')} "
        f"P5={hit['freq'].get('min_gpu_freq_mhz')}-{hit['freq'].get('peak_gpu_freq_mhz')}MHz "
        f"(sysman={sysman_enabled})",
        flush=True,
    )

    if report_dir:
        suffix = "_tq" if "turboquant" in kv_dtype else ""
        # `report_variant` ("" for Qwen, "_gemma4"/"_gemma4_mtp" for Gemma)
        # comes BEFORE the `_tq` quant suffix. Qwen passes "" → stem identical
        # to before; Gemma's distinct suffix prevents the perf-sweep-<label>
        # filename collision that had Gemma overwriting Qwen's 1K-8K reports.
        stem = f"perf-sweep-{label.lower()}{report_variant}{suffix}"
        out_path = report_dir / f"{stem}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        # Nightly quality capture (#618): record the Phase-5 (prompt -> output)
        # pair next to the perf metrics so the downstream judge stage can grade
        # the output. We capture the headline (median) Phase-5 sample's output.
        quality_capture.write_quality_report(
            report_dir,
            kind="perf-sweep",
            stem=stem,
            model=model_id,
            interactions=[{
                "input_messages": msgs(prompt_B),
                "output": hit.get("output_text", ""),
                "finish_reason": hit.get("finish_reason"),
                "max_tokens": decode_tok,
            }],
        )

    # ── Pass criteria ──
    # Phase-1 warmup actually ran a prefill (JIT compiled); Phase-3 produced a
    # real warm TTFT over a real prompt.
    assert jit_warmup["prefill_ms"] > 0, f"[{label}] JIT-warmup prefill is 0 (warmup didn't run?)"
    assert warm["server_ttft_ms"] > 0, f"[{label}] ttft_warm is 0"
    assert pb_tok > 0, f"[{label}] prompt_tokens is 0 (prompt not loaded?)"
    # P3 (and P1) MUST be genuine COLD prefills (radix MISS) at the right chunk
    # count — else TTFT is contaminated by an unexpected prefix hit.
    assert not warm["m2_radix_hit"], \
        f"[{label}] Phase-3 (prompt_B) unexpectedly radix-HIT — warm TTFT contaminated"
    # Cold prefill must actually have run. The exact chunk count is
    # arch-dependent (chunk size 2048 gemma4 / 4096 qwen), so assert the
    # arch-agnostic floor `ceil(pb_tok / 4096)` (a LOWER bound that holds for
    # both cadences — a smaller chunk only ever produces MORE chunks) rather
    # than an exact 4096-derived count.
    _min_chunks = -(-pb_tok // 4096)  # ceil at the LARGEST plausible chunk → lower bound
    if warm["prefill_chunk_count"] is not None:
        assert warm["prefill_chunk_count"] >= _min_chunks, \
            f"[{label}] Phase-3 ran {warm['prefill_chunk_count']} chunks, expected >= {_min_chunks} " \
            f"(lower bound at 4096-chunk cadence) — cold prefill partially skipped"
    assert tps_thr > 0, f"[{label}] throttled decode_tps is 0"
    # P5 semantics depend on the ENGINE-MEASURED chunk count (#588 off-by-one
    # fix; arch-aware chunk size since 2026-06-08):
    #   * multi-chunk (Phase-3 prefill_chunk_count ≥ 2): full-prompt radix-hit
    #     forks the last honest chunk-boundary and replays only the LAST CHUNK
    #     → m2_radix_hit=True, 0 < matched < prompt_len, prefill_ms < warm.
    #   * single-chunk (prefill_chunk_count == 1): no interior boundary →
    #     snap_pos=None → clean cold prefill → m2_radix_hit=False. Phase-5 then
    #     measures cooled-clock cold decode (still a valid unthrottled sample).
    # NOTE the multi-vs-single split is by MEASURED chunks, not prompt-token
    # count, because the chunk size differs per arch (gemma4=2048, qwen=4096):
    # a 2792-tok gemma4 prompt is 2 chunks @2048 and DOES radix-hit.
    if expect_hit:
        assert hit["m2_radix_hit"], \
            f"[{label}] Phase-5 (multi-chunk) expected radix HIT on identical prompt_B, got " \
            f"miss — is engine.radix_fullprompt_hit honored? matched={matched}/{pb_tok}"
        # Last-chunk replay must cost strictly LESS than the full cold prefill.
        # (Saved fraction = (n-1)/n: ~50% at 8K, ~94% at 64K.)
        assert hit["prefill_ms"] < warm["prefill_ms"], \
            f"[{label}] Phase-5 prefill {hit['prefill_ms']}ms not < warm {warm['prefill_ms']}ms " \
            f"(last-chunk replay should be cheaper than full cold prefill)"
        # A genuine interior chunk boundary was reused: matched is a positive
        # page-aligned prefix STRICTLY inside the prompt (one+ full chunk
        # reused, last chunk replayed). The reused amount = chunk_size ×
        # (chunks-1), which is arch-dependent (≥2048 gemma4 / ≥4096 qwen), so
        # we assert the arch-agnostic invariant `0 < matched < pb_tok` rather
        # than a 4096 constant.
        assert 0 < matched < pb_tok, \
            f"[{label}] Phase-5 radix-hit matched={matched} not a valid interior " \
            f"boundary (expected 0 < matched < {pb_tok}, ≥1 full chunk reused)"
        if draft_rung is not None:
            # The draft-window cap holds: the reused rung never enters the
            # last (w - 1) prompt tokens the draft must read fresh.
            assert matched <= pb_tok - (radix_draft_window - 1), \
                f"[{label}] Phase-5 matched={matched} above the draft-window cap " \
                f"{pb_tok - (radix_draft_window - 1)} (window {radix_draft_window})"
    else:
        # Single-chunk prompt, no rung under the draft-window cap, or a
        # radix-bypassing engine path: Phase-5 is a cold prefill.
        assert not hit["m2_radix_hit"], (
            f"[{label}] Phase-5 unexpectedly radix-HIT (expect_hit=False: single-chunk "
            f"prompt, no rung under the draft-window cap (rung={draft_rung}), or a "
            f"radix-bypassing engine path) matched={matched}/{pb_tok}")
    assert tps_unthr > 0, f"[{label}] un-throttled decode_tps is 0"
    assert hit["completion_tokens"] > 0, f"[{label}] Phase-5 produced no tokens"
    # unthrottled evidence is RECORDED, not hard-failed: the decode_tps delta + freq
    # fields are surfaced for human/HWiNFO reading (on-chip sysman is null on
    # this BMG). Only the radix-hit + prefill-skip MECHANISM (which removes
    # prefill-heating before the 2nd decode) is asserted above.
    if comparison["decode_tps_gain_pct"] is not None and comparison["decode_tps_gain_pct"] < -2.0:
        comparison["warning"] = (
            f"un-throttled decode_tps {tps_unthr:.1f} < throttled {tps_thr:.1f} "
            f"({comparison['decode_tps_gain_pct']:.1f}%); check accept "
            f"(thr={warm['mtp_accept_rate']} unthr={hit['mtp_accept_rate']}) / external HWiNFO freq."
        )
        print(f"  [warmctl {label}] NOTE: {comparison['warning']}", flush=True)
    return result


# ---------------------------------------------------------------------------
# BF16 cases (1K-32K): Radix + MTP
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_BF16,
                         ids=[c[0].lower() for c in CASES_BF16])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-RADIX-MTP-PERF')
def test_perf_sweep_bf16(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # 5-phase warm-controlled protocol (cold-JIT TTFT / warm TTFT + throttled decode /
    # radix-hit unthrottled decode). Replaces the prior single-request sweep.
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens, perf_report_dir)


# ---------------------------------------------------------------------------
# TQ case (64K): Radix + MTP + TurboQuant
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_TQ,
                         ids=[c[0].lower() for c in CASES_TQ])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode', 'A1-kv-quant'])
@pytest.mark.quant('Q4_K_M-RADIX-MTP-TQ-PERF')
def test_perf_sweep_tq(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # 5-phase warm-controlled protocol (see test_perf_sweep_bf16).
    _run_perf_case_warmctl(base_url, label, "turboquant_k3v4", max_ctx, target_tokens, perf_report_dir)


# ---------------------------------------------------------------------------
# Gemma 4 cases (1K-8K): AR-only baseline
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_GEMMA4,
                         ids=[c[0].lower() for c in CASES_GEMMA4])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2'])
@pytest.mark.quant('Q4_K_M-PERF-GEMMA4')
def test_perf_sweep_gemma4_ar(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # AR-only Gemma 4 26B-A4B-it baseline. Server is launched with --no-mtp
    # by the Q4_K_M-PERF-GEMMA4 ci-profile. 5-phase warm-controlled protocol
    # (see test_perf_sweep_bf16 docstring).
    # report_variant="_gemma4" so the report lands at perf-sweep-<label>_gemma4.json
    # and does NOT overwrite Qwen's canonical perf-sweep-<label>.json.
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens, perf_report_dir,
                           report_variant="_gemma4")


# ---------------------------------------------------------------------------
# Gemma 4 cases (1K-8K): MTP K=2 chained drafting (Phase 13b api default)
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_GEMMA4,
                         ids=[c[0].lower() for c in CASES_GEMMA4])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-RADIX-MTP-PERF-GEMMA4')
def test_perf_sweep_gemma4_mtp(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # Gemma 4 MTP-on perf sweep. Server is launched with --mtp-gguf <gemma4-mtp>
    # by the Q4_K_M-RADIX-MTP-PERF-GEMMA4 ci-profile (K=2 chained drafting +
    # MainEmbed defaults set in Phase 13b). 5-phase warm-controlled protocol
    # (see test_perf_sweep_bf16 docstring).
    # report_variant="_gemma4_mtp" — distinct from both Qwen (canonical) and
    # the Gemma AR sweep (_gemma4), so all three coexist in one report_dir.
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens, perf_report_dir,
                           report_variant="_gemma4_mtp")


# ---------------------------------------------------------------------------
# Pruned-v2 (192-expert) cases (8K/32K/64K): MTP via reused 256-expert draft head
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_PRUNEDV2,
                         ids=[c[0].lower() for c in CASES_PRUNEDV2])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2', 'M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-RADIX-MTP-PERF-PRUNEDV2')
def test_perf_sweep_prunedv2(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # Qwen3.6-pruned-v2 (192-expert) MTP-on perf sweep (8K/32K/64K, bf16 KV,
    # no TQ — smaller model fits 64K bf16 directly). Server launched with
    # --mtp-gguf <reused 256-expert MTP draft head> by
    # Q4_K_M-RADIX-MTP-PERF-PRUNEDV2. 5-phase warm-controlled protocol (see
    # test_perf_sweep_bf16 docstring). report_variant="_prunedv2" keeps the
    # report stem distinct from the 256-expert canonical perf-sweep-<label>.json.
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens, perf_report_dir,
                           report_variant="_prunedv2")


# ---------------------------------------------------------------------------
# Qwen3.8-27B dense (32K): AR-only + the ADR-007 §2.3 bandwidth-roofline gate
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_QWEN38,
                         ids=[c[0].lower() for c in CASES_QWEN38])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2'])
@pytest.mark.quant('Q4_K_M-PERF-QWEN38-27B')
def test_perf_sweep_qwen38(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # AR-only Qwen3.8-27B-Q4_K_M dense-FFN baseline. Server launched with
    # --no-mtp --max-concurrent 1 --max-ctx 37888 --kv-cache-dtype bf16 by
    # the Q4_K_M-PERF-QWEN38-27B ci-profile (engine defaults for GDN
    # snapshot slots / prefill chunk size — see ADR-007 §3.3 Phase 5
    # correction). 5-phase warm-controlled protocol
    # (see test_perf_sweep_bf16 docstring). report_variant="_qwen38" keeps the
    # stem distinct from Qwen3.6's canonical perf-sweep-<label>.json.
    #
    # This is the ONLY perf-sweep case that asserts a numeric throughput gate.
    # Perfsweep is mechanism-only elsewhere by design (ADR-007 §2.6) — do NOT
    # copy this assertion onto the other families. Catalog suite=Perf (HG-005:
    # a perf row never carries none, which would put it in a feature-enable
    # quality selection); the gate may fail at first light (2.5-3.5 tok/s vs
    # the 70% bar) and is calibrated in the perf session.
    res = _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens,
                                 perf_report_dir, report_variant="_qwen38")
    c = res["comparison"]
    util = c["decode_bw_util_pct"]
    assert util is not None, (
        f"[{label}] decode_bw_util_pct is None — the engine did not emit "
        f"laiath_metrics.features.decode_bytes_per_token "
        f"(got {c['decode_bytes_per_token']!r}); the ADR-007 §2.3 gate cannot "
        f"be evaluated. Is KV bf16 and is this an ABI>=0.21 engine.dll?")
    assert util >= DECODE_BW_UTIL_GATE_PCT, (
        f"[{label}] decode_bw_util_pct {util:.1f}% < {DECODE_BW_UTIL_GATE_PCT}% "
        f"of {c['decode_bw_peak_gbps']} GB/s (ADR-007 §2.3): effective "
        f"{c['decode_effective_bw_gbps']:.1f} GB/s = "
        f"{c['decode_bytes_per_token'] / 1e9:.2f} GB/tok x "
        f"{c['decode_tps_unthrottled']:.2f} tok/s. "
        f"Diagnose in ADR-007 §2.5 order: (1) gate/up/down_kq_soa unpopulated -> "
        f"silent AOS fallback, (2) quant_matvec_batched_soa_kq_bf16in not firing, "
        f"(3) any '[LAIATH][gdn-residency] ... path=host_roundtrip' server-log line.")


# ---------------------------------------------------------------------------
# Ternary-Bonsai-2.5-27B (PTQ1_0) AR, 4K/8K: measurement only (no assertion)
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_BONSAI27B,
                         ids=[c[0].lower() for c in CASES_BONSAI27B])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2'])
@pytest.mark.quant('PTQ1_0-PERF-BONSAI27B')
def test_perf_sweep_bonsai27b_ar(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # AR-only Ternary-Bonsai-2.5-27B measurement. Server launched by the
    # PTQ1_0-PERF-BONSAI27B ci-profile. No throughput assertion: the verdict
    # is the epic stage-exit's (roofline ratio), not this test's.
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens,
                           perf_report_dir, report_variant="_bonsai27b")


# ---------------------------------------------------------------------------
# MiniCPM-V-4.7-35B-A3B text-only (1K/8K/32K): AR-only, GDN/FA hybrid
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_MINICPM,
                         ids=[c[0].lower() for c in CASES_MINICPM])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2'])
@pytest.mark.quant('Q4_K_M-PERF-MINICPM-V47-35B-A3B')
def test_perf_sweep_minicpm_v47(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # AR-only MiniCPM-V-4.7-35B-A3B text-only baseline. Server launched with
    # --no-mtp --max-concurrent 1 --max-ctx 37888 --kv-cache-dtype bf16 by
    # the Q4_K_M-PERF-MINICPM-V47-35B-A3B ci-profile. 5-phase warm-controlled
    # protocol (see test_perf_sweep_bf16 docstring). report_variant="_minicpm_v47"
    # keeps the report stem distinct from the other families' canonical
    # perf-sweep-<label>.json.
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens,
                           perf_report_dir, report_variant="_minicpm_v47")


# ---------------------------------------------------------------------------
# Qwen3.8-27B DFlash2 accept-rate regression guard (ADR-013)
# ---------------------------------------------------------------------------

# The idx19 factorial prompt (`pass_bar_prompts.json`), verified via two
# independent cold-server reproductions (2026-08-22) to drive DFlash2's
# accept-length near its block_size=8 ceiling (mean_accept_len=7.750/8,
# decode_tps 14.13-14.95 tok/s). See
# the local dflash2 repro README (path omitted) for the full
# repro record (exact launch command, request body, server log lines).
_DFLASH2_IDX19_PROMPT = (
    "Write a Python function to compute the factorial of a non-negative "
    "integer using recursion."
)


@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-PERF-QWEN38-27B-DFLASH2')
def test_dflash2_accept_guard_qwen38(base_url):
    # Cheap per-commit signal that DFlash2's draft-model/kernel path hasn't
    # silently regressed, far cheaper than the full 24-prompt pass-bar sweep
    # (ADR-013). Server launched via the Q4_K_M-PERF-QWEN38-27B-DFLASH2
    # ci-profile (--dflash2-draft, --no-mtp, --max-concurrent 1, bf16 KV,
    # max-ctx 8192).
    #
    # Posts the exact idx19 request body directly via `requests`. Uses the
    # top-level `thinking: false` field to disable reasoning (needed to
    # reproduce the repro-recorded 154-token / finish_reason=stop shape the
    # thresholds below were calibrated on). NOTE: this previously sent a bare
    # top-level `enable_thinking: false`, which LAIATH does NOT recognise (only
    # top-level `thinking` or `chat_template_kwargs.enable_thinking` are
    # honored) -- so thinking was left at the session default. The calibration
    # (finish_reason=stop at 154 tokens for a factorial fn) is consistent with
    # thinking-OFF, so this switch to the honored field is behaviour-preserving
    # and also guards against the #1402 C3 session-default flip (Qwen3.x
    # template default is thinking-ON) silently re-enabling reasoning here.
    sess = requests.Session()
    sess.trust_env = False  # bypass the box's HTTP_PROXY/HTTPS_PROXY, which
    # otherwise intercepts localhost requests with a spurious 403 (see the
    # repro README's `--noproxy` note).
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]

    r = sess.get(f"{url}/ready", timeout=30)
    assert r.ok and r.json().get("ready"), f"server not ready: {r.text}"
    model_id = sess.get(f"{url}/v1/models", timeout=10).json()["data"][0]["id"]

    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": _DFLASH2_IDX19_PROMPT}],
        "max_tokens": 256,
        "temperature": 0,
        "seed": 0,
        "thinking": False,
    }
    resp = sess.post(f"{url}/v1/chat/completions", json=body, timeout=1800)
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:500]}"
    data = resp.json()
    laiath = data.get("laiath_metrics", {})
    feats = laiath.get("features", {})
    if isinstance(feats, str):
        feats = json.loads(feats)

    finish_reason = data["choices"][0]["finish_reason"]
    completion_tokens = data.get("usage", {}).get("completion_tokens", 0)
    decode_tps = laiath.get("decode_tps", 0.0)
    m5_cycles = feats.get("m5_cycles", 0)
    m5_accepted = feats.get("m5_mtp_accepted", 0)
    mean_accept_len = ((m5_accepted + m5_cycles) / m5_cycles) if m5_cycles else 0.0

    print(f"[dflash2-guard] finish_reason={finish_reason} completion_tokens={completion_tokens} "
          f"decode_tps={decode_tps:.3f} mean_accept_len={mean_accept_len:.3f} "
          f"(m5_cycles={m5_cycles} m5_mtp_accepted={m5_accepted})", flush=True)

    # Thresholds derived from two independent cold-start reproductions
    # (2026-08-22): observed mean_accept_len=7.750/8 exactly (both runs),
    # decode_tps in [14.13, 14.95] tok/s, completion_tokens=154,
    # finish_reason=stop.
    assert mean_accept_len >= 7.0, (
        f"mean_accept_len {mean_accept_len:.3f} < 7.0 floor (observed 7.750 "
        f"twice; ~9.7% margin above the floor, still far above the "
        f"'draft path effectively dead' floor of ~1.0) — DFlash2's "
        f"draft-model/kernel accept path may have regressed.")
    # NOTE: this tps floor was calibrated on the local dev box, NOT
    # the reference PTL box. If this flakes on tps only
    # after landing, recalibrate the floor from a real measurement
    # (precedent: test_perf_sweep_qwen38's first-light gate note above).
    assert decode_tps >= 12.0, (
        f"decode_tps {decode_tps:.3f} < 12.0 floor (observed min 14.13 on "
        f"this box; ~15% headroom for cross-machine variance).")
    assert finish_reason == "stop", (
        f"finish_reason {finish_reason!r} != 'stop' (expected natural EOS, "
        f"not the 256-token cap).")
    assert completion_tokens >= 100, (
        f"completion_tokens {completion_tokens} < 100 (observed 154; "
        f"catches truncation/degeneration).")


# ---------------------------------------------------------------------------
# Qwen3.8-27B DFlash2 (1K-32K): speculative-decode context-length sweep
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_DFLASH2,
                         ids=[c[0].lower() for c in CASES_DFLASH2])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['Nightly'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M5-spec-decode'])
@pytest.mark.quant('Q4_K_M-PERF-QWEN38-27B-DFLASH2-SWEEP')
def test_perf_sweep_qwen38_dflash2(base_url, perf_report_dir, label, target_tokens, max_ctx):
    # Qwen3.8-27B DFlash2 speculative-decode sweep. Server launched with
    # --dflash2-draft --no-mtp --max-concurrent 1 --max-ctx 40960 by the
    # Q4_K_M-PERF-QWEN38-27B-DFLASH2-SWEEP ci-profile. The 32K bucket is only
    # runnable since ADR-016's memory work (peak 24044.9 MB / 26031 MB).
    # Radix is on by default here (Qwen3.8-27B target, fits device memory; the
    # boot line reads `[dflash2] radix on=1`): the mc 1 solo route caps its
    # prefix match at prompt_len - 2047 (draft window 2048) and reuses chunk-end
    # rungs, so Phase 5 is a last-chunk replay from the 4096-multiple rung under
    # that cap when one exists (16K/32K buckets) and a second cold prefill
    # otherwise (1K-8K buckets; then decode_tps_unthrottled is not a
    # clock-recovered sample). See docs/features/dflash-speculative-decoding.md
    # "Radix (default on)".
    # NOTE mechanism-only, like every family except test_perf_sweep_qwen38:
    # do NOT add a throughput gate here (ADR-007 §2.6).
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens, perf_report_dir,
                           report_variant="_qwen38_dflash2", radix_draft_window=2048)


# ---------------------------------------------------------------------------
# MiniCPM-V-4.7-35B-A3B text-only DSpark (block 15) twin of the AR sweep above
# ---------------------------------------------------------------------------

# laiath-marker-block
@pytest.mark.parametrize("label,target_tokens,max_ctx", CASES_MINICPM,
                         ids=[c[0].lower() for c in CASES_MINICPM])
@pytest.mark.wl('PERF-SWEEP')
@pytest.mark.suite(['none'])
@pytest.mark.tier('e2e')
@pytest.mark.status('active')
@pytest.mark.needs_gpu('inference')
@pytest.mark.model('server-bound')
@pytest.mark.feature(['M2-cache-l2'])
@pytest.mark.quant('Q4_K_M-PERF-MINICPM-V47-35B-A3B-DSPARK')
def test_perf_sweep_minicpm_v47_dspark(base_url, perf_report_dir, monkeypatch,
                                       label, target_tokens, max_ctx):
    # DSpark (block 15) twin of test_perf_sweep_minicpm_v47: same 5-phase
    # protocol, server launched by the Q4_K_M-PERF-MINICPM-V47-35B-A3B-DSPARK
    # ci-profile. Prints mean_accept_len from laiath_metrics.features,
    # token-weighted: sum(accepted + cycles) / sum(cycles) over every request
    # that ran DSpark cycles (plan.md 11.4). _post_messages is wrapped (not edited)
    # to observe each request's features.
    seen = []
    real_post = _post_messages

    def spy(*a, **kw):
        out = real_post(*a, **kw)
        seen.append(out[2])
        return out

    monkeypatch.setitem(globals(), "_post_messages", spy)
    _run_perf_case_warmctl(base_url, label, "bf16", max_ctx, target_tokens,
                           perf_report_dir, report_variant="_minicpm_v47_dspark",
                           radix_capable=False)
    tot_acc = tot_cyc = 0
    for f in seen:
        cycles = f.get("m5_cycles", 0) or 0
        if cycles:
            tot_acc += (f.get("m5_mtp_accepted", 0) or 0) + cycles
            tot_cyc += cycles
    mean_accept_len = (tot_acc / tot_cyc) if tot_cyc else 0.0
    print(f"[dspark-perf {label}] mean_accept_len={mean_accept_len:.3f}", flush=True)
