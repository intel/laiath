# WL-17: SMOE Prefill-Arena Concurrent (mc=2) Availability + Coherence

## Summary

On-demand (`suite=none`, NOT in `ALL_WL_IDS` — mirrors WL-16's exclusion
pattern) coverage for the SMOE (SSD MoE expert offload) reusable-arena
pipelined prefill path (implied by `--ssd-moe-enable`, task
`smoe-pruned-v2-wl14-gaps` Step 1) under `--max-concurrent 2`.

Runs 2 concurrent sessions (~9.6K input tokens each, distinct domains, cold/
distinct KV) against the Qwen3.6-35B-A3B pruned-v2 (192-expert) model with
SSD MoE expert offload AND the prefill arena both enabled. Validates that the
arena is safely shared/serialized across concurrent sessions — both sessions
must complete with no cross-session content leakage and non-empty output —
now that `expert_prefill_pool::take()` failures are request-scoped Fatal
errors instead of process-killing panics (`state.rs` Fatal-arm handling).

## CI Profile

- `Q4_K_M-RADIX-MTP-SMOE-PRUNEDV2-MC2` —
  `--max-concurrent 2 --max-ctx 16384 --ssd-moe-enable --ssd-pool-stats`
  (the prefill arena is implied by `--ssd-moe-enable`; bf16 KV, deliberately
  no TurboQuant flag — the SMOE x TurboQuant combination is unvalidated).

## Key Metrics

| Metric | Source |
|--------|--------|
| `all_sessions_complete` | scenario assert |
| `no_cross_session_content` | scenario assert (isolation_keywords per session) |
| `content_non_empty` | scenario assert |
| `ssd_expert_hits` / `ssd_expert_misses` | Expert pool hit/miss counters in feature trace |

## Configuration

| Parameter | Value |
|-----------|-------|
| Pool fraction | 60% (default) |
| Prefill arena | ON (implied by `--ssd-moe-enable`) |
| MTP draft | k=2 |
| Output tokens | 512/session |
| Turns | 1 |
| Input tokens | ~9.6K/session |
| Concurrency | 2 |
| max-ctx | 16384 (fixture is ~9.5K+512 tokens; mc=2 auto-cushions the block pool 3x, so no need to reserve extra KV headroom the way the mc=1 WL-14 profile does — over-reserving here would mask real arena memory pressure behind spare KV slack) |
| Cache | Cold/distinct per session |
