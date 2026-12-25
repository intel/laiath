# Branch N — Radix prefix cache NOT hit (or hit rate low) in an e2e case → measure the miss class first; most are a server-argument mismatch (GDN slots, chunk size, KV pool), not an engine bug

> Authority for the mechanism: `docs/features/radix-attention.md` (§3.3 replay point, §3.5 ladder, §4 bypass table, §5 eviction, §8 observability). This branch is the debug-side triage and the config arithmetic; it does not restate the mechanism.
> Env names: `skills/debug/laiath_env_flag_reference/SKILL.md` ("KV / radix cache" and "Radix-miss config" tables).

- **Symptom**: a case expects reuse (second request, next turn, followers of a shared prefix) but `usage.cached_tokens` / `m2_radix_matched_tokens` is 0 or far below the shared prefix, TTFT shows a full prefill, or `/v1/stats` `radix_cache.hit_rate` is low.
- **Decision**: before reading engine code, classify the miss from three observables. A radix miss that comes from the launch arguments is an **environment/config finding** (Branch 0 `env`), not a product bug: do not patch the engine to hide it.
- **Do not edit the case's own knobs** (server args, `LAIATH_*` env) — Testset discipline in `debug.md`. Prove the corrected config as a debug-graph experiment with explicit overrides, then return `NEXT: plan <id> — TESTSET-WRONG <profile or plan file:line>` carrying the computed arguments and the evidence below (a case whose arguments cannot give the reuse it asserts contradicts its own spec line).

## Step N0 — measure (zero-cost, read-only)

| Observable | Where | Reading |
|---|---|---|
| `m2_radix_hit`, `m2_radix_matched_tokens` (= snap_pos actually reused), `m2_radix_replayed_tokens` (= prompt_len − snap_pos), `m2_radix_kv_matched_tokens` | per-request feature trace (`RFeatureTrace`, `laiath-engine-abi/src/lib.rs`) and `engine.rs` | **`kv_matched > 0` but `matched == 0` = KV matched, no usable GDN rung → class C/D.** `kv_matched == 0` = tree miss → class A/E/G |
| `/v1/stats` `radix_cache`: `prefix_match_hits/misses/partial`, `evictions`, `tree_nodes` | `docs/features/radix-attention.md` §8 | `evictions` climbing with `tree_nodes` small = pool pressure (class E). A "hit" is also counted when the request then cold-prefills (identical full prompt) |
| Effective launch config | diagnostics build: `LAIATH_HTTP_TRACE_FILE` (writes launch argv and every `LAIATH_*` value); else the server log. `LAIATH_VERBOSE=1` prints `[mem] BlockPool sizing: ... cushion_mul= ... fa_blocks=` | Read what the process really got; the CLI→env forwarders set an env only when the CLI value is non-zero and the env is unset (`laiath-api.rs:714-753`) |
| Tracing events (grep the server log) | `radix_disabled`, `radix_full_match_cold`, `radix_hit_fallback_to_cold`, `gdn_reserve_clamped`, `gdn_cache_region_small`, `gdn_state_pool_init_failed`, `radix_image_guard_fired`, `gdn_restore_miss`, `gdn_restore_host_miss`, `gdn_disk_seed_stale`, `radix_evict_one_lru` (trace level) | each names one class below |

## Step N1 — classify (first match wins; cheapest first)

| Class | Evidence | Cause and direction |
|---|---|---|
| **A. Radix bypassed** | `radix_disabled` event; or no match events at all | `LAIATH_FORCE_DISABLE_RADIX` set to **any** value (`0` also disables: checked with `is_ok()`); per-request extra `engine.disable_radix`; DFlash2 draft without `--dflash2-radix` (and a scheduler draft slot); DSpark configured (always off); DropKV evicting request never publishes. Fix: unset / add `--dflash2-radix`; DSpark/DropKV are by design (case is TESTSET-WRONG) |
| **B. Identical full prompt** | `radix_full_match_cold`, `matched_len >= prompt_len` | By design (#588): cold prefill unless the request carries `engine.radix_fullprompt_hit`. Not a config fix; the case must change the prompt or set the extra |
| **C. KV matched, no usable GDN rung (chunk too large)** | `kv_matched > 0`, `matched == 0`, entry matched, `snap_pos` none, no `gdn_*` warning | GDN models reuse only at a snapshot **rung**, captured at **prefill chunk ends**. A rung `p` is usable iff `p <= matched_len`, `p < prompt_len`, `prompt_len - p != 1`. If the shared prefix `P` ends before the first chunk end, nothing is usable: with the per-arch default chunk (CLI help: qwen35moe 4096, gemma4 2048, others 512; confirm in the startup log) a 3000-token shared prefix has no rung. Fix: `--prefill-chunk-size c` with `c <= P / k` for `k` wanted rungs (WL/CI profiles use 512 or 256: `workloads/ci-profiles/*RADIX*`, `*WL11*`). GDN-free models (Gemma 4) use multiples of the chunk size: a prompt shorter than one chunk never reuses |
| **D. GDN cache region too small** | warn `gdn_reserve_clamped` or `gdn_cache_region_small`; hit works for one turn then degrades; `matched` lands far below `P` | Retained ladder depth = `min(slots − 2, LAIATH_GDN_BOUNDARY_CAP (default 4), cache_region)`, `cache_region = slots − reserved_live`, `reserved_live` default `max_concurrent + 1` clamped to `slots − 1` (`lib.rs:2972`, `gdn_reserve.rs:23`). Slots default 16 (12 under NVMe offload; `lib.rs:2949`). Fix: raise `--gdn-snapshot-slots`, or lower `LAIATH_GDN_RESERVED_LIVE` (each slot is ~90 MB on Qwen3.6; WL-11 ran slots 7 + reserved 4 → region 3 to fit memory). Multi-turn: `--gdn-snapshot-policy recent` (geometric spreads rungs and loses the tip turn by turn); deeper ladder: `LAIATH_GDN_BOUNDARY_CAP`. A final-state snapshot is also skipped when the pool has fewer than 6 free slots (`radix-attention.md` §3.5) |
| **E. KV BlockPool too small → entries evicted** | `evictions` rising, `tree_nodes` ~1, `kv_matched == 0` on the second request although the prompt is identical up to `P` | Pool = `max_concurrent × ceil(max_ctx/64) × cushion + 8` blocks; default cushion 2 when `max_concurrent <= 1` or offload, else 3 (`lib.rs:2016`; the `--pool-cushion` CLI help text says 1x/3x and is stale). An explicit `--pool-blocks` replaces the formula and must hold **retained prefix + all live sessions**: `>= ceil(P/64) + max_concurrent × ceil((suffix+gen)/64) + 8`. `--pool-cushion 1` with a tight `--pool-blocks` (WL-11: `ceil(max_ctx/64)`) works only when one shared copy of the prefix fits beside the live suffixes. Eviction is reactive on allocation failure, so a case that fills the pool evicts the cached prefix first. Inkling-2: `P = mc x ceil(max_ctx/64) + 8` (additive cushion, no multiplier); `--pool-blocks` may be below 64 but not below `ceil(max_ctx/64) + 1`; the `INKLING2-KV-POOL ... max_concurrent=<mc> source=formula\|override(LAIATH_POOL_BLOCKS=<n>)` line shows which rule applied (E4 override dropped, E1 mc 1 vs 4) |
| **F. Concurrent cold start** | N simultaneous requests share a prefix, all miss, none of them published yet | `--prefix-wait` (`LAIATH_PREFIX_WAIT=1`: later requests defer behind the peer's pending insert). `--radix-midflight-share` only for truly concurrent never-warmed sessions: on sequential e2e it burns the GDN pool (a permanent node per chunk) and causes class D |
| **G. Prompt tokens differ** | `kv_matched == 0` yet both prompts look equal | The key is the token sequence. Compare `LAIATH_PROMPT_IDS_HASH` / the two token lists: a timestamp or id in the system prompt, tool-list order, `--default-thinking` (CI passes `off`; it changes the template), images (key uses the image hash and position), chat-template scaffold (`radix_persist_len` trims the generation prompt). Not an engine fault |
| **H. Restore / fork failure** | `radix_hit_fallback_to_cold` ("likely GDN pool exhausted"), `gdn_restore_miss`, `gdn_disk_seed_stale` | GDN pool exhausted during `from_radix_hit` (go to D), or an offload restore miss: check `--nvme-offload-dir`, `--kv-tiers`, `LAIATH_KV_SPILL_POLICY` (offload profile sets `selective:1`) |

KV reuse is page-granular: `reuse = floor(matched/64) × 64` blocks, the sub-page tail is recomputed. A miss of fewer than 64 tokens is not a miss.

## Step N2 — compute the configuration, then prove it

Inputs: `max_concurrent` mc, `max_ctx`, shared prefix `P`, per-request suffix+generation `S`, turns, model arch, offload on/off, memory ceiling (`/laiath:memory-formula`).

1. `--prefill-chunk-size c`: pick `c` so that `P / c >= 2` rungs fit in the ladder (512 default for a GDN case; 256 for short prompts around 2–10K).
2. GDN: `reserved_live = mc + 1` (default). Need `cache_region = slots − reserved_live >= min(4, P / c)`, so `slots >= mc + 1 + min(4, P/c)` (default 16 satisfies this for mc <= 4). Memory-tight: keep slots small and lower `LAIATH_GDN_RESERVED_LIVE`, keeping `region >= 1`.
3. KV: `pool_blocks >= ceil(P/64) + mc × ceil(S/64) + 8`; leave `--pool-blocks` unset when memory allows, so the cushion formula covers it.
4. Multi-turn: `--gdn-snapshot-policy recent`. Concurrent shared cold prefix: `--prefix-wait`.
5. **Predict, then compare.** Expected `m2_radix_matched_tokens` is the largest retained rung `<= min(matched_len, prompt_len − 2)`, about `floor(P/c) × c` when the ladder keeps that rung. Run the case's request twice on a fresh server (debug-graph experiment, explicit overrides, never the case's own file): observed equal to predicted = config proven. Observed below predicted = ladder depth shortfall (D) or eviction (E); observed 0 with `kv_matched > 0` = still C.
6. Report the five numbers (mc, c, slots/reserved_live, pool_blocks, P) with the predicted and observed `matched`, and which class matched.

## Related

- [Branch F](branch-f-inconsistent-repeated-requests-radix.md) — radix hit gives a different answer (correctness), the opposite problem.
- [Branch G](branch-g-perf-regression-directions.md) item 2 — hit-rate collapse seen as a perf regression; come here for the classes.
- [Branch I](branch-i-startup-unhealthy-directions.md) — `gdn_state_pool_init_failed` / a pool that does not fit at startup.
- `workloads/def/wl-11-128k-3session-q4km-optimizations.md` §3 — worked slots / reserved_live / pool-blocks example (its default `reserved_live = mc+4` is older than the code's `mc+1`).
