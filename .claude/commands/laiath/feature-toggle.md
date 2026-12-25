---
description: "Reference and workflow for enabling or disabling LAIATH per-request and server-wide engine features."
---

# feature-toggle — Enable/Disable Each Engine Feature

> **⚠️ ABI v0.7 cleanup (2026-05-30).** Any reference below to
> `engine.disable_tier2_cache`, `--kv-tier2-mb`, `--kv-cache-dir`,
> `--kv-tier3-gb`, or `paired_profile` examples labelled `tier2-on /
> tier2-off` is OBSOLETE. The session-level USM↔SSD tier cache was
> removed; only `engine.disable_radix` and `engine.disable_mtp`
> per-request knobs survive.
>
> **2026-06-01:** the `--radix-cache` CLI flag and `LAIATH_RADIX_CACHE`
> env are also gone. Radix prefix cache is **always enabled** (paged KV
> is the sole backend). Only `engine.disable_radix: "1"` per-request
> survives — there is no engine-wide off any more.
>
> Server-wide compression toggle is `LAIATH_KV_FORMAT=turboquant_k3v4`
> (or `--kv-cache-dtype`). This skill needs a focused rewrite to drop
> the dead rows.

Single source of truth for **how to turn each laiath-engine feature
on/off**, across three knob tiers:

| Tier | Scope | When to use |
|---|---|---|
| 1. Per-request `extras` | Single HTTP request | A/B within one running server. Same memory layout. No server restart. **Preferred for ablation.** |
| 2. Engine-wide CLI / env | Whole server process | Server-level default. Needs restart. Use when no per-request knob exists. |
| 3. `paired_profile` JSON | Bench harness leg | Declarative A/B inside a workload spec. Runners (`single_turn.py`, `multi_turn.py`) loop over entries, merge each `extras` into every chat completion call, and report per-leg metrics under `analysis.paired_results`. |

**Slash command**: `/laiath:feature-toggle [<feature>]`

If no `<feature>` is given, the skill prints the full inventory below.

---

## Feature inventory

| Feature | Tier 1 (per-request `extras`) | Tier 2 (engine-wide) | **Recommended** | Source |
|---|---|---|:---:|---|
| **Radix prefix cache** | `engine.disable_radix: "1"` | *(none — always on; paged KV is the sole backend as of 2026-05-30)* | **per-request** (only option) | `laiath-engine/src/state.rs:8386`, `schema.rs:101` |
| **MTP speculative decode** | `engine.disable_mtp: "1"` | `--no-mtp` CLI / `LAIATH_MTP_MODE=single` env | **engine-wide** | `state.rs:1390`, `schema.rs:99` |
| **Tier-2 KV cache** | `engine.disable_tier2_cache: "1"` | `--kv-tier2-mb 0` CLI | **engine-wide** | `state.rs:1456` |
| **Continuous batching (CB)** | *(intentionally none — CB is a **cross-session** scheduling decision; per-request opt-out would let one request affect other concurrent requests' batched-kernel amortization. See "Gaps" row below.)* | `LAIATH_DISABLE_CB=1` env (PR #491) | engine-wide (only option) | `state.rs:557, 787, 905` |
| **TurboQuant K3V4** | *(none — engine-wide only)* | `--kv-cache-dtype turboquant_k3v4` + `--tq-min-context N` adaptive gate + `--kv-cache-skip-layers 0,1,...` | engine-wide (only option) | `laiath-api.rs:127` |
| **Chunked prefill** | *(none — not toggleable)* | *(none — see "Why chunked prefill is not a toggle" below)* | N/A | `engine-base/model/generate.rs:294-302` |

Truthy parsing for all `engine.disable_*` extras: `"1"`, `"true"`, `"yes"`, `"y"` (case-sensitive). Anything else → false / default behaviour.

### Recommendation rationale

The "Recommended" column reflects **production-validated paths**, NOT a uniform "per-request is always better" rule. The choice differs per feature:

- **Radix → per-request only.** Engine-wide off no longer exists: paged KV is the sole backend (2026-05-30 flat-backend removal), so the radix prefix tree is always wired in at engine init. Per-request `engine.disable_radix: "1"` bypasses `match_prefix_and_lock` + insert for *this* request only, while keeping the paged code path live for everyone else (TurboQuant K3V4 KV layout, SharedBlockPool, MTP shared backing, GDN snapshot pool all still depend on it).
- **MTP → engine-wide preferred.** `--no-mtp` is the **well-exercised default-off path** (every non-MTP smoke test, every WL run without `<stem>-MTP.gguf`). It avoids loading MTP head weights and scratch pool entirely. The per-request `engine.disable_mtp` exists for paired_profile A/B (wl-04, wl-06) and works, but it keeps MTP weights resident (~150 MB+) which wastes UMA memory if you'll never use MTP for the lifetime of this server instance.
- **Tier-2 KV cache → engine-wide preferred.** `--kv-tier2-mb 0` disables the LRU + eviction worker at engine init (no allocation, no background thread). Per-request `engine.disable_tier2_cache` only short-circuits reads/writes for one request — the tier-2 LRU still exists, still consumes the budget, still contends with the live session's GPU memory. Engine-wide off is cleaner and is the validated production path.

Quick rule of thumb: **per-request is the right pick when the engine-wide off path would also drop a foundational code path that other features depend on** (Radix is the canonical example today). For features that are leaf optimizations or have a clean "not loaded" engine-wide path (MTP, tier-2), engine-wide is cleaner.

---

## Why chunked prefill is not a toggle

Chunked prefill is **structurally load-bearing for Radix attention**, not an
independent feature. The chunked-prefill scheduler exists primarily to
provide GDN snapshot capture points along the prompt:

> Run prefill in `gdn_snapshot_interval`-sized chunks so each chunk ends
> on a boundary — a post-chunk `capture_snapshot_if_crossed` grabs GDN
> state AT that boundary. The result is used by the warm turn's
> `match_prefix_and_lock` + `from_radix_hit` fork.
> — `engine-base/model/generate.rs:294-302`

This means:

- **No `engine.disable_chunked_prefill` extras key.** Per-request opt-out
  would orphan the mid-prompt GDN snapshots and corrupt Radix's warm-replay
  contract — there's nothing for `from_radix_hit` to reuse.
- **No CLI flag.** Removing chunking would also break the bounded-scratch
  invariant: a single-shot prefill at 32K context allocates a ~14 GB
  ScratchBuffers (vs ~50 MB at chunk=512), an instant OOM on a 28 GB UMA
  iGPU.
- **The env vars `LAIATH_PREFILL_CHUNK_SIZE` / `LAIATH_PREFILL_CHUNK`
  exist but are size-tuning knobs, not toggles** — they ARE NOT listed
  in the feature inventory above. Setting them to `≥ max_ctx` does NOT
  yield a clean "chunked prefill off" comparison; it yields a broken
  Radix path AND an OOM. Setting them too low (below
  `MIN_PREFILL_CHUNK_TOKENS=128`) is clamped by the scheduler. The
  safe granularity-study band is `[128, ~max_ctx/2]`, and even then
  you're tuning granularity, not toggling the feature.

If you ever genuinely need to study "what if chunked prefill weren't
here", the experiment is **not** a feature flag — it's a code-level
rewrite (remove the chunked path, remove GDN snapshots, accept the
OOM at long context). Don't treat this row like the others.

---

## Canonical paired_profile shapes

These are the JSON snippets you drop into a workload case's
`fixture_overrides.paired_profile` array. The runner loops over entries
and reports each leg's metrics under `analysis.paired_results`.

### Radix on vs off

```json
"paired_profile": [
  {"label": "radix-on",  "extras": {}},
  {"label": "radix-off", "extras": {"engine.disable_radix": "1"}}
]
```

The empty `extras: {}` is the baseline (radix enabled per the server config). The off-leg sends `engine.disable_radix: "1"` per request, which bypasses `match_prefix_and_lock` + the insert, so byte-zero radix lookups always miss.

### MTP on vs off (AR-only)

```json
"paired_profile": [
  {"label": "mtp-on",  "extras": {}},
  {"label": "ar-only", "extras": {"engine.disable_mtp": "1"}}
]
```

`engine.disable_mtp: "1"` skips MTP scratch acquire for this request → runs through the AR-only decode path (`decode_step_fast`). MTP weights stay loaded; only the spec-draft/verify code path is bypassed.

### Tier-2 cache on vs off

```json
"paired_profile": [
  {"label": "tier2-on",  "extras": {}},
  {"label": "tier2-off", "extras": {"engine.disable_tier2_cache": "1"}}
]
```

### 4-way matrix (cache × MTP — from wl-06)

```json
"paired_profile": [
  {"label": "ar-flat",   "extras": {"engine.disable_mtp": "1", "engine.disable_radix": "1"}},
  {"label": "ar-radix",  "extras": {"engine.disable_mtp": "1"}},
  {"label": "mtp-flat",  "extras": {"engine.disable_radix": "1"}},
  {"label": "mtp-radix", "extras": {}}
]
```

A pair of binary toggles → 4 legs → measurable speedup of `mtp-radix` vs `ar-flat` (the asserted ablation outcome in wl-06).

---

## The inter-leg tier-2 LRU pollution gotcha

**Every paired-profile workload JSON has had to document this.** When
two legs replay identical prompts, the second leg's prefill can hit
the tier-2 LRU populated by the first leg, **regardless of any
`engine.disable_*` extras** — `engine.disable_radix` only bypasses
radix prefix-tree lookup, not tier-2 cache reads. The leg sees a
warm-prefill metric and the radix-off measurement is contaminated.

Mitigations the workloads use today:

1. **Fixed leg ordering**: cold leg (radix-off / ar-flat / no cache) goes
   FIRST so it can't ride on warm tier-2 entries laid down by a prior
   leg. Reverse ordering produces wrong numbers.
2. **`anti_cache: true` in fixture_overrides**: forces a per-leg fresh
   prefix on turn 1 so each leg cold-starts the prompt — used by
   `wl-06`'s `radix-32k-multiturn-throughput` (line 212).
3. **(Pending) per-request `engine.disable_tier2_cache`** — exists at the
   engine surface (`state.rs:1456`) but workload JSONs haven't migrated
   all 4-config matrices to use it yet. Adding it to the off-legs is a
   cleaner fix than (1)+(2).

---

## Gaps (features without per-request extras)

These need engine-wide knobs today. If you need an A/B inside one
running server, the only path is restart-between-legs.

| Feature | Why no per-request knob | Workaround for A/B |
|---|---|---|
| Continuous Batching | **By design — engine-wide only.** A per-request `engine.disable_cb` was considered (2026-05-28) and explicitly declined to avoid semantic confusion: unlike `engine.disable_mtp` / `engine.disable_radix` (which only steer *this request's* code path), CB is a *cross-session* scheduling decision — one request opting out has side effects on other concurrent requests (they lose weight-read amortization across the batch). Keeping it engine-wide makes the "did CB fire?" question unambiguous per server instance. | Two server instances on different ports (one with `LAIATH_DISABLE_CB=1`); compare results offline. |
| TurboQuant K3V4 | KV-cache dtype is allocated once at engine init — flipping mid-run would need a full KV repack. | Same: two server instances, `--kv-cache-dtype bf16` vs `--kv-cache-dtype turboquant_k3v4`. |
| Chunked Prefill | **Not a feature toggle.** See dedicated explainer ("Why chunked prefill is not a toggle") above. The env vars `LAIATH_PREFILL_CHUNK_SIZE` / `LAIATH_PREFILL_CHUNK` exist but are size-tuning knobs, intentionally excluded from this inventory. | **N/A — don't try.** The "off" experiment is a code rewrite, not a flag. |

To **add a new per-request toggle** for features in the gap table, first
check whether the gate is **per-request** (independent code-path choice
for *this* request) or **cross-session** (scheduling decision affecting
all concurrent requests). The CB row above is the canonical example of
a cross-session gate that was deliberately NOT made per-request — don't
re-litigate that decision without re-reading the "By design" note.

For per-request candidates, follow the existing pattern:

1. Add `engine.disable_<feature>` to the `schema.rs` docs (lines 99-105 region).
2. Add `let req_disable_<feature> = extras_get_flag(&request.extras, "engine.disable_<feature>");` at the use site in `state.rs`.
3. Combine with engine-wide state: `let effectively_disabled = state.<feature>_disabled || req_disable_<feature>;` and gate downstream code accordingly.
4. Add a row to this table.
5. Add a `paired_profile` example in a relevant workload JSON.

---

## Tier-2 ad-hoc usage (curl)

If you just want to send one request with a feature disabled without
authoring a workload JSON:

```bash
TOKEN_OR_NONE=""   # this repo's HTTP API doesn't require auth
PORT=18090
MODEL="Qwen3.6-35B-A3B-UD-Q4_K_M"

curl -sS -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "model": "${MODEL}",
  "messages": [{"role":"user","content":"Count 1 to 30."}],
  "max_tokens": 64,
  "temperature": 0.0,
  "stream": false,
  "extras": {
    "engine.disable_radix": "1"
  }
}
EOF
)" | python -m json.tool
```

Drop the `extras` block (or set the value to `"0"`) to compare against
the on-leg. The `laiath_metrics.features` block in the response
indicates which paths actually ran (e.g. `m2_radix_hit`,
`m3_batched_gpu`, `m5_mtp_drafted`) — use it as the per-leg signal
when scripting an ad-hoc A/B.

---

## Verifying the gate actually fired

For each toggle, the canonical signal in `laiath_metrics.features`:

| Toggle | Signal when DISABLED | Signal when ENABLED |
|---|---|---|
| `engine.disable_radix` | `m2_radix_hit: false`, `m2_radix_matched_tokens: 0` | `m2_radix_hit: true` on a warm-prefix request |
| `engine.disable_mtp` | `m5_mtp_drafted: 0`, `m5_cycles: 0` | `m5_mtp_drafted > 0`, `m5_cycles > 0` |
| `engine.disable_tier2_cache` | no engine reader; no observable m1_hit_tier effect (`m1_hit_tier` / `m1_state_tier` tier codes 0/4/5/6: 0 = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe; 1-3 reserved) | no engine reader; no observable m1_hit_tier effect |
| `LAIATH_DISABLE_CB=1` | `m3_batched_gpu: false`, `m3_batched_decode_steps: 0` | `m3_batched_gpu: true`, `m3_batched_decode_steps > 0` |
| `--kv-cache-dtype turboquant_k3v4` | (engine-wide) — observe `mem_peak_kv_mb` is ~9/16 of bf16 baseline (theoretical 7/16, derated for decompress-kernel overhead — see WL-12 roofline) | bf16 baseline KV footprint |

These signals are stable acceptance criteria — assert them in
`paired_results` after each leg.

---

## Anti-patterns

- ❌ Don't blindly default to per-request `extras` everywhere — follow the **Recommended** column in the inventory. For Radix per-request is preferred (preserves the Paged backend that downstream features depend on); for MTP and Tier-2 KV the engine-wide path is the validated default. The earlier blanket rule "always prefer per-request because byte-comparable" is incorrect for features whose engine-wide off cleanly avoids a whole allocation.
- ❌ Don't reverse leg ordering in `paired_profile` (warm leg first → cold leg's measurements get tier-2-polluted).
- ❌ Don't set `extras.engine.disable_radix: "true"` (capital `T`) — parser is case-sensitive lowercase. Use `"1"` or `"true"` (lower).
- ❌ Don't expect `engine.disable_*` to also disable the corresponding tier-2 entry. They're separate gates.
- ❌ Don't add the same `engine.disable_X` extras key to BOTH legs of a paired_profile — that defeats the comparison. Always: on-leg uses `extras: {}`, off-leg uses `extras: {<one disable key>: "1"}`.

---

## See also

- `/laiath:start-laiath-api` (S-552) — launch the server with the right engine-wide knobs before any per-request A/B.
- `dt pr create --base <base>` (base from `.laiath/worktree.yaml`; push of the task's own branch and PR create need no approval, D10) — open a PR with the test-result block (see PR #491 for the canonical commit-message shape).
