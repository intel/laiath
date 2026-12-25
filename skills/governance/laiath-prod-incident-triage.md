---
name: laiath-prod-incident-triage
description: Use when the laiath-api server has crashed, hung, produced wrong output, or regressed in production. Enforces replay-first triage — baseline bundle, save failing request, clean-target replay, then deep tools. Forbids the "profile first" instinct.
---

# LAIATH Production Incident Triage Skill

Replay-first debug loop for `laiath-api` server incidents. The discipline is:
read the live signal surface, capture state, save the failing request,
reproduce on a clean target, then — and only then — reach for VTune or
`LAIATH_DUMP_HIDDEN`.

The anti-pattern this SKILL exists to prevent: "the server crashed, let me
attach VTune". You cannot profile an incident you haven't reproduced, and you
cannot reproduce without the exact state that produced it.

---

## When to use

- `laiath-api` segfaults, panics, or exits non-zero in production.
- The server hangs (TTFT > 60s on prompts that previously finished in
  sub-second).
- Wrong output: garbled tokens, infinite EOS loops, wrong language, top-1
  token disagreement with a prior known-good run.
- Throughput regression: steady-state decode tok/s dropped ≥ 20% from the
  last benchmark baseline (Benchmarks repo).
- Streaming SSE disconnects mid-response.
- 500-class responses from `/v1/chat/completions` that previously worked.

Do NOT use this SKILL for dev-loop reproduction (use the Benchmarks repo runners), for kernel correctness bugs (use `laiath-pytorch-validation.md`),
or for build failures.

---

## Step 0 — Live signal check (cheap elimination, always run)

Before touching bash or restarting anything, read the server's own live
signal surface. This is an **elimination** pass, not a diagnosis step: for
most LAIATH incidents (numerics/kernel-correctness, UAF, deadlock) every
field below will read nominal, because the defect lives inside a single
request's forward pass where none of these counters look. Run it anyway —
it's one HTTP round-trip and it occasionally finds the answer directly.

This is mechanical, judgment-free collection — it's `runner`'s job, not
the diagnosing agent's. Run the bundle script (mirrors sglang's
`incident_artifact_tool.py collect-bundle`; it hits `/health`, `/ready`,
`/v1/stats`, `/v1/metrics`, writes each response into `$INCIDENT_DIR`, and
computes a `SUMMARY.txt` with threshold-triggered signals — pure arithmetic
on the response, not a verdict):

```bash
python skills/governance/scripts/incident_bundle.py collect \
  --base-url "$LAIATH_API" --outdir "$INCIDENT_DIR"
```

The equivalent raw curls, if you need to hit one endpoint ad hoc without the
script:

```bash
curl -s "$LAIATH_API/../health"
curl -s "$LAIATH_API/../ready"
curl -s "$LAIATH_API/../v1/stats"
curl -s "$LAIATH_API/../v1/metrics"
```

What to look at in `/v1/stats`:

- `radix_cache.hit_rate` collapsed vs. the last known-good baseline → suspect
  cache eviction or a deploy that changed prompt shapes, not kernel math.
- `offload_stats` non-zero when offload should be disabled, or
  `restore_misses` climbing → NVMe offload budget/eviction pressure.
- `sysman`/VRAM per-tag gauges trending up across requests with no matching
  drop → capture a second incident bundle and compare the gauges before assuming a code
  regression.

What to look at in `/v1/metrics`:

- `laiath_scheduler_rejected_total` rising or `laiath_scheduler_queue_depth_p95`
  high → admission/capacity pressure, not a per-request bug.
- `laiath_kernel_fallbacks_total` non-zero when it shouldn't be → an ESIMD
  path silently fell back to scalar (perf regression, not correctness).
- `laiath_ttft_milliseconds` / `laiath_tpot_milliseconds` p95/p99 vs. the last
  benchmark baseline → confirms/denies "it's slower" before
  you reach for a profiler.

If `/health` itself fails, stop here — this is a startup/crash/hang problem,
not a live-signal-collection problem. Go straight to Step 1 for the crash
bundle.

---

## Step 1 — Collect baseline bundle

Before touching anything, capture the running state. Name the output file
`laiath-incident-<YYYYMMDD-HHMMSS>.tar.gz`.

```bash
INCIDENT_DIR="./laiath-incident-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$INCIDENT_DIR"

# Binary + toolchain identity
laiath/target/release/laiath-api --version        > "$INCIDENT_DIR/version.txt"
uname -a                                          > "$INCIDENT_DIR/uname.txt"
sycl-ls                                           > "$INCIDENT_DIR/sycl-ls.txt"
xpu-smi discovery                                 > "$INCIDENT_DIR/xpu-smi.txt"
xpu-smi stats -d 0 -n 10                          > "$INCIDENT_DIR/xpu-stats.txt"
rustc --version                                   > "$INCIDENT_DIR/rustc.txt"

# Model identity
sha256sum "$LAIATH_GGUF"                          > "$INCIDENT_DIR/gguf.sha256"
git -C laiath rev-parse HEAD                      > "$INCIDENT_DIR/git.sha"
cp laiath/Cargo.lock                                "$INCIDENT_DIR/"

# Server state
pgrep -a laiath-api                               > "$INCIDENT_DIR/pid.txt"
du -sh ~/.laiath/ ~/.laiath/kv_cache/ 2>/dev/null > "$INCIDENT_DIR/disk.txt"
ls -la ~/.laiath/                                 > "$INCIDENT_DIR/dot-laiath.txt"

# Last 1000 lines of server stdout/stderr (adjust path to your log sink)
tail -n 1000 ~/.laiath/logs/laiath-api.stderr     > "$INCIDENT_DIR/stderr.tail"
tail -n 1000 ~/.laiath/logs/laiath-api.stdout     > "$INCIDENT_DIR/stdout.tail"

tar czf "${INCIDENT_DIR}.tar.gz" "$INCIDENT_DIR"
```

The bundle is the single artifact that gets shared with anyone helping
triage. No screenshots, no pasted snippets.

---

## Step 2 — Save the failing request

Capture the exact wire-level request and response. If the report came from
a user, ask for the request ID from the response headers (LAIATH emits
`x-laiath-request-id`).

```bash
# Request body — full HTTP POST payload
cat > "$INCIDENT_DIR/request.json" <<'EOF'
{
  "model": "Qwen3.5-35B-A3B-Q4_K_M",
  "messages": [...],
  "stream": true,
  "temperature": 0.0,
  "seed": 42
}
EOF

# Response — full stream including SSE events, even partial
curl -N -D "$INCIDENT_DIR/response.headers" \
  -H "Content-Type: application/json" \
  -d @"$INCIDENT_DIR/request.json" \
  "$LAIATH_API/chat/completions" > "$INCIDENT_DIR/response.sse" 2>&1

# Wall-clock timings
date -u > "$INCIDENT_DIR/capture-ts.txt"
```

If streaming broke mid-response, save the partial `response.sse` verbatim
(do NOT try to clean it up). The truncation point is diagnostic.

If the incident was "wrong output" rather than crash, capture two
responses: the failing one and a response to the same request from the
last known-good binary (from `$INCIDENT_DIR/git.sha`-1).

---

## Step 3 — Clean-target replay

Reproduce on a clean target before any deep diagnostics. The lock-file
hygiene in this step catches a common post-PR-1 failure mode where a
crashed writer left `.laiath.lock` behind.

```bash
# Kill any running server
pkill -f laiath-api || true
sleep 2

# Clean KV cache state (preserves weights; only clears runtime state)
ls -la ~/.laiath/                       # verify .laiath.lock is GONE
                                        # (PR-1 durability work; a crashed
                                        # writer can orphan the lock file)

# Restart with the same flags + pinned seed. Radix prefix cache is
# always-on as of 2026-06-01 — there is no separate tier-2/tier-3 SSD KV
# cache to clear; size the server with --max-ctx / --max-concurrent instead.
LAIATH_SEED="$(jq -r '.seed' $INCIDENT_DIR/request.json)" \
  laiath/target/release/laiath-api \
  --model "$LAIATH_GGUF" \
  --max-ctx N --max-concurrent N \
  [... other flags from the original invocation ...] \
  > ~/.laiath/logs/laiath-api.stdout 2> ~/.laiath/logs/laiath-api.stderr &

# Wait for /ready
until curl -s "$LAIATH_API/../health" | grep -q ready; do sleep 1; done

# Re-POST the saved request
curl -N \
  -H "Content-Type: application/json" \
  -d @"$INCIDENT_DIR/request.json" \
  "$LAIATH_API/chat/completions" > "$INCIDENT_DIR/replay.sse"

# Compare
diff "$INCIDENT_DIR/response.sse" "$INCIDENT_DIR/replay.sse" \
  > "$INCIDENT_DIR/diff.txt"
```

Three outcomes:

- **Replay reproduces** — proceed to Step 4 with confidence.
- **Replay does not reproduce** — the bug is state-dependent. Go to
  Step 5 (known-bad ruling) before giving up.
- **Replay partially reproduces** — different failure shape. Capture both
  bundles; they're likely two bugs.

---

## Step 4 — Deep tools (only if replay reproduces)

Escalate by cost, not by curiosity. Do NOT skip to VTune.

1. **`RUST_LOG=debug` (cheap)** — restart the server with
   `RUST_LOG=debug,laiath_api=trace,laiath_cache=trace`. Re-POST.
   Look for: tokenizer disagreement, cache eviction events, scheduling
   lane switches, fallback markers (see `skills/test/laiath-fallback-gate.md`).
   90% of production incidents are diagnosed here.

2. **`LAIATH_DUMP_HIDDEN=.laiath/tmp/laiath-hidden` (medium)** — re-POST with
   the env var set. Bisect the forward pass by layer; compare against a
   known-good hidden-state dump from the last release binary. See
   `skills/kernel/laiath-pytorch-validation.md` for the dump format and the
   reference-data layout.

3. **`vtune --collect gpu-hotspots` (expensive, last resort)** — only
   when the first two tools have narrowed the fault to a kernel-level
   behavior (stall, BW collapse, launch-count explosion). Configure per
   `skills/profiling/laiath-vtune-profiling.md`.

Reaching VTune before Step 1-3 almost always wastes a profiling run,
because the bundle was missing the state needed to re-trigger the bug
inside the profiler process.

---

## Step 5 — Known-bad ruling

If replay did not reproduce, the bug is state-dependent. Check the
recurring LAIATH incident shapes:

- **Radix cache collapse** — check Step 0's `/v1/stats` `radix_cache.hit_rate`
  against the last known-good baseline. A collapsed hit rate after a deploy
  or prompt-shape change explains a latency regression that replay alone
  won't reproduce (the replay request itself is a cold miss either way).
  A/B with `LAIATH_FORCE_DISABLE_RADIX` to confirm radix involvement before
  suspecting kernel math (see `debug-decision-tree` Branch F).
- **Cache-hit logits-skip path → stale logits** — the fast path that
  skips logits recomputation on cache hit is gated on tokenizer-id
  match. If the gate mis-fires, the response carries yesterday's logits.
  Search logs for `logits_skip_path=1`.
- *(Historical, tier cache removed as of ABI v0.7 / 2026-06-01 — kept for the
  general lesson, not as an active check)*: **orphan-sweep lock leak** — a
  crashed writer could orphan a `.laiath.lock` file and prevent an eviction
  sweep from running, letting a bounded on-disk store grow unbounded. The
  radix cache today has no equivalent lock-file failure mode, but "a crashed
  writer can leave state that silently defeats an eviction/cleanup path" is
  worth checking for in any new on-disk cache (NVMe offload, MoE expert SSD
  store) — see `offload_stats` in Step 0.

If none of these fit, proceed to ruling out intermittent causes.

---

## Ruling out intermittent causes

- **Thermal throttling** — `xpu-smi stats -d 0 -n 60 -i 1` during a
  reproduce attempt. Arc 140V downclocks under sustained load after
  ~90s. If clock drops below ~1.8 GHz during the repro window, the
  throttling is the shape and the fix is workload scheduling, not a code
  change.
- **OS driver reload** — `dmesg | grep -Ei 'i915|xe|drm' | tail -n 30`.
  A Level-Zero driver reload mid-run invalidates kernel caches and
  produces a one-shot perf cliff on the next run.
- **Disk full on NVMe offload / expert SSD store** — `df -h` the configured
  `LAIATH_NVME_OFFLOAD_DIR`/`LAIATH_MOE_SSD_STORE_DIR`. When it runs out,
  writers can block silently; effect is TTFT hangs. Cross-check
  `offload_stats.restore_misses` / `budget_evictions` from Step 0's
  `/v1/stats` first — a healthy budget-eviction count rules this out cheaply.

---

## Example worked case

> Historical (pre-ABI-v0.7): the tier-3 SSD KV cache this example diagnoses
> was removed 2026-06-01. Kept for the *shape* of the loop — bundle → save
> request → replay → escalate by cost — not as a still-applicable mechanism;
> today's equivalent check is Step 0's `radix_cache`/`offload_stats` reads.

TTFT regressed from 180ms to 2100ms after upgrading from
`d0f10df → 3a8b1c2`. Step 1 bundle captured. Step 2 saved the failing
request (chat completion with 400-token system prompt, 12-turn history).
Step 3 replay reproduced immediately. Step 4.1 with
`RUST_LOG=debug,laiath_cache=trace` showed `kv_cache::tier3::read:
cold miss` on every first-turn request. The bundle `disk.txt` had
`~/.laiath/kv_cache = 47 GB` against a configured 16 GB cap. Root cause:
`.laiath.lock` left by a writer that crashed at `3a8b1c2-1` prevented
orphan sweep from running; tier-3 grew unbounded, every read became a
cold-path disk scan. Fix: `rm ~/.laiath/kv_cache/.laiath.lock`, restart;
TTFT returned to 180ms within three requests.

---

## Output contract

- **Problem class**: [crash / hang / wrong-output / perf regression /
  stream disconnect / 5xx]
- **What was checked**: [bundle fields reviewed, replay outcome, which
  deep tools were invoked, with `file:line` anchors from log lines]
- **Strongest signal**: [the single most diagnostic log line or metric,
  quoted verbatim, with its location in the bundle]
- **Current best hypothesis**: [1 sentence, with confidence]
- **Ruled out**: [bulleted — thermal, driver reload, disk-full, known-bad
  shapes from Step 5, each with why]
- **Next step**: [one concrete action — e.g., "revert 3a8b1c2 on main
  while fix for orphan-sweep lock handling is drafted"], whose
- **Production risk**: None / Low / Medium / High, with 1-sentence
  justification

---

## Related skills

- `debug-decision-tree` (`skills/debug/debug_decision_tree/SKILL.md`) —
  once Step 0/1 narrow the symptom class, route to Branch G (perf
  regression), Branch H (hang/timeout), or Branch I (startup/unhealthy) for
  candidate root-cause directions; correctness/quality symptoms (wrong
  output) route to Branches A-F instead.
- `gather_tdr_info_skill` — GPU-side crash / Windows TDR with a dump
  artifact; not this skill's "hang" (which is host-side, process alive).
