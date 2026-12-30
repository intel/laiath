---
feature_id: mtp-speculative-decoding
feature_name: MTP Speculative Decoding
spec_id: mtp-speculative-decoding
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Feature: MTP Speculative Decoding (Qwen3.5 / 3.6 family)

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
Short names: `state.rs` = `laiath-engine/src/state.rs`; `mtp_qwen.rs` = `laiath-engine-base/src/model/mtp_qwen.rs`;
`pool.rs` = `laiath-engine-base/src/model/mtp_scratch_pool.rs`; `generate.rs` = `laiath-engine-base/src/model/generate.rs`;
`verify.rs` = `laiath-engine-base/src/model/forward/qwen/verify.rs`; `lib.rs` = `laiath-engine-base/src/lib.rs`.
The Gemma 4 variant is a separate code path: see `gemma4-mtp-speculative-decoding.md`.
See also `model-forward-contract.md` for the target forwards (prefill, decode, verify) this feature calls and the state each owns.

## 1. Summary

- MTP here is a draft head that ships with the model (a separate `-MTP.gguf` companion, or the NextN block embedded in the main GGUF). Each round the head drafts `k` tokens (default 2, clamp 1..=8), the main model verifies `[last_confirmed, d_0 .. d_{k-1}]` in ONE forward pass (M = k+1 rows), and the longest matching prefix plus one bonus token is emitted (`accepted + 1` tokens per main forward).
- Acceptance is exact match of the draft token against the posterior per position (`state.rs`); the draft only decides how many tokens one forward yields. For a greedy request the posterior is the main model's argmax. A sampled request on the single-session bypass builds it with the AR sampler over the verify rows (section 9).
- The draft head has its own 1-layer paged KV (the "MTP pool", index-aliased to the FA block ids) and consumes the main model's post-final-norm hidden state. It reuses the main model's token embedding and LM head.
- Main-model GDN (linear-attention) state is advanced by the verify forward for all M rows; per-token snapshots are written during verify and the committed prefix is restored from them on rejection (`rollback_gdn_to_committed`). FA KV needs no rollback beyond resetting `session.pos`.
- Production path is the scheduler state machine (`AwaitMtpPrefill -> ReadyToDraft -> ReadyToVerify`), with cross-session batched draft/verify at `max_concurrent >= 2` (see `continuous-batching.md`). A single-session blocking "legacy bypass" exists as a fallback (section 4).

## 2. Scope

| Item | Where |
|---|---|
| Head weights, uniform companion (20 tensors, Q4_0 or Q8_0) | `mtp_qwen.rs` (tensor names, `load`, dtype check) |
| Head weights, embedded NextN block (`blk.<idx>.nextn.*`, mixed per-projection dtypes; MoE or dense FFN) | `mtp_qwen.rs` (`load_embedded`), `lib.rs` |
| Draft step (M=1) and chained draft | `mtp_qwen.rs` (`mtp_draft_step_inner_opt`) |
| Batched N-session draft step | `mtp_qwen.rs` (`batched_mtp_draft_step_n_sessions`), driver `state.rs` |
| MTP KV prefill | `mtp_qwen.rs` (`mtp_prefill_soa`), driver `state.rs` |
| Verify forward (single / N sessions) | `verify.rs` (`fast_batched_verify_qwen`), `verify.rs` (`batched_verify_n_sessions_m_qwen`) |
| Scheduler state machine and step functions | `pool.rs` (`SpecPhase`), `pool.rs` (`MtpSlotState`), `state.rs` |
| Legacy blocking bypass | `state.rs` (`run_mtp_speculative_qwen`) -> `generate.rs` (`generate_speculative_soa`) |
| Mode / pool | `pool.rs` (`MtpOperatingMode`), `pool.rs` (`MtpScratchPool`) |

Architectures: Qwen35 dense and Qwen35 MoE configs with `mtp_block_idx` (embedded) or a companion GGUF. The companion loader is MoE-shaped only (`mtp_qwen.rs`, `dense_ffn: None`); the embedded loader detects dense (`ffn_gate.weight`) vs MoE (`ffn_gate_exps.weight`) and errors if neither exists (`mtp_qwen.rs`).

## 3. Mechanism

### 3.1 Head loading (engine init)

1. `laiath-api` resolves the companion path (`laiath-api/src/bin/laiath-api.rs:no_mtp`): `--no-mtp` sets `LAIATH_NO_MTP=1` and passes none; else `--mtp-gguf <path>`; else a sibling `<stem>-MTP.gguf` next to the main GGUF if it exists; else none.
2. `lib.rs`: with a path, the head GGUF's `general.architecture` is probed; `gemma4_mtp` goes to the Gemma loader, anything else to `MtpHeadWeightsSoa::load` (a load error is swallowed: no MTP, no message). Without a path, and unless `LAIATH_NO_MTP` is set, the embedded NextN block at `weights.config.mtp_block_idx` is loaded (`load_embedded`; an error logs `mtp_embedded_load_failed` and runs without MTP).
3. Companion loader requires `mtp.fc.weight` dtype Q4_0 (2) or Q8_0 (8), all quantized tensors the same dtype (`mtp_qwen.rs`). Q4_0 additionally builds SOA copies (`mtp_qwen.rs-...`) and a bf16 router shadow. Embedded loader records per-projection dtypes (`fc_dtype`, `attn_*_dtype`, `gate/up/down_exp_dtype`) and does not build K-quant SOA copies.
4. The fast draft kernels need Q4_0 SOA: `fast_draft` is true only if `LAIATH_MTP_FAST_DRAFT != 0` and `mtp_fast_draft_eligible(fc_dtype == 2, bf16 scratch present, all four attn SOA present)` (`mtp_qwen.rs`). Mixed-quant embedded heads use the dtype-aware slow path.
5. MTP is refused together with DFlash2 (`lib.rs`) and DSpark (`dspark_init_decision`, `lib.rs`); init returns `ConfigUnsupported`.

### 3.2 Memory objects

- MTP KV pool: a 1-layer `SharedBlockPool` with the same `total_blocks` and `kv_stride` as the FA pool (`lib.rs`), allocated as `shared_mtp_kv_backing` when the paged backend is active. The KV-budget math doubles per-block KV bytes whenever any MTP head is loaded (`mtp_mul = 2`, `lib.rs`).
- Legacy scratch `state.mtp_scratch` (`lib.rs`, `max_ctx + 512` positions) and the pooled scratch `state.mtp_scratch_pool` (`lib.rs`, `pool_size = mtp_mode.pool_size()`, each sized for `max_ctx + 2 + 16`). Both exist only if `shared_mtp_kv_backing` exists; pool allocation failure logs `mtp_scratch_pool_alloc_failed` and leaves the pool `None`.
- `MtpOperatingMode::select` (`pool.rs`): no head -> `Disabled`; `LAIATH_MTP_MODE=concurrent|single` forces `Concurrent{pool_size=max_concurrent}` / `SingleLongCtx`; else `max_concurrent >= 2` -> `Concurrent`, otherwise `SingleLongCtx` (pool of 1). `permits_batching(n)` is true only for `Concurrent` with `pool_size >= n` (`pool.rs`).
- Per-session `MtpSlotState` (`pool.rs`): scratch index, phase, `draft_tokens`, `mtp_kv_checkpoint`, `last_confirmed`, `last_hidden`, `generated`, `verify_start_pos`, counters (`total_drafted`, `total_accepted`, `rounds_step0_survived`, `rounds_step1_survived`, `rounds_total`), `draft_size`, `all_hidden_states`, `mtp_kv_from_shared`.

### 3.3 Prefill and seeding (`step_spec_mtp_prefill`, `state.rs`)

1. Main-model chunked prefill appends each chunk's hidden states to `ms.all_hidden_states` (`state.rs`). `step_spec_mtp_prefill` is only run after the scheduler moves the request to `Speculating(AwaitMtpPrefill)` (final chunk done), one sweep per driver tick (`state.rs`).
2. Cold: `kv_pos = 0`, `mtp_prefill_soa(head, weights, all_hidden, prompt_ids, ...)` (`state.rs`). It builds `seq_len - 1` MTP KV entries, entry `j` pairing the main hidden of token `j` with the embedding of token `j+1`. Batched (one projection launch at M = seq_len-1) when `seq_len >= 65` and `LAIATH_MTP_BATCHED_PREFILL != 0` (`LAIATH_MTP_BATCHED_PREFILL_MIN_M` overrides 65), else per-position (`mtp_qwen.rs`). A resource-exhaustion failure in the batched path aborts the request instead of falling back (`mtp_qwen.rs`).
3. Admission-time radix hit (`slot.radix_snap_pos = Some(p)`): replay only the suffix `[p..]`: `kv_pos = prompt_len - len(all_hidden)/h`, `mtp_prefill_soa` over the suffix; degenerate cases (prompt ends at `p`, or nothing prefilled) just set `kv_pos` (`state.rs`).
4. Per-chunk shared-KV skip (`mtp_kv_from_shared`, set at `state.rs`): the MTP prefill forward is skipped, `kv_pos = prompt_len`, and `last_hidden` is a zero vector (`state.rs`, zero). UNVERIFIED: whether the MTP slab at the shared block ids holds valid data; the skip path does not check `mtp_filled` and the generic scheduler finalize writes `mtp_filled: false` (`state.rs`; not traced whether it is gated off for MTP slots).
5. Seed: first token = argmax of the main prefill logits with EOS masked to -inf (`state.rs`), emitted, appended to `generated_history`. `last_hidden` = LAST `h` floats of `all_hidden` (indexed from the end so the radix replay path is correct, `state.rs`). Phase becomes `ReadyToDraft`; `on_mtp_prefill_complete` moves the scheduler state. The first token is not passed to the scheduler's `generated_tokens` (section 8).
6. The chunk scratch donor (`chunked_scratch`) aliased by the batched MTP prefill is released afterwards (`state.rs`). A DropKV prefill-end round runs after the MTP KV exists (`state.rs`).

### 3.4 Draft (`step_spec_draft`, `state.rs`)

`k = ms.draft_size`; `mtp_kv_checkpoint = mtp_buf.kv.kv_pos()`; then k sequential head steps (`state.rs`):

- Step 0: `mtp_draft_step_soa(prev_hidden = last_hidden (host), token = last_confirmed, draft_pos = session.pos)`.
- Steps 1..k-1: `mtp_draft_step_chained(prev_hidden = None, prev_token_device = &argmax_out[i-1])`. The previous step's argmax stays on device and the embedding row is produced by a device dequant-gather (Q4_0, Q8_0, Q4_K only, `mtp_qwen.rs`); the hidden used is the head's own post-`output_norm` output of the previous step (`buf.normed`, copied to `buf.hidden` after a `gpu.sync()`, `mtp_qwen.rs`).
- All k token ids are downloaded in one D2H after the loop (`state.rs`).

One head step (`mtp_draft_step_inner_opt`, `mtp_qwen.rs`):

1. `enorm(embed(token))` and `hnorm(hidden)` into the two halves of `concat` (order `[embed || hidden]`; `LAIATH_MTP_SWAP` swaps), `fc` projection `[2h -> h]` into `hidden` (`mtp_qwen.rs`).
2. One full-attention decoder layer: `attn_norm`, Q+gate projection (interleaved split), K, V, per-head q/k norm, RoPE at `draft_pos`, write K/V into the MTP KV at `kv_pos`, SDP over `kv_pos + 1` positions (`fa_decode_sdp_with_paging` when the shape needs it, else the main-model chunked decode SDP), `sigmoid(gate) * attn`, output projection, residual (`mtp_qwen.rs`).
3. `ffn_norm` then MoE (router, top-k, routed experts, sigmoid-gated shared expert) or, for a dense embedded head, a SwiGLU FFN (`mtp_qwen.rs`), residual.
4. `output_norm`, LM head using the MAIN model's `output` weights (bf16-in SOA matvec on the fast path), device argmax into `argmax_out[slot]` (`mtp_qwen.rs`). No EOS masking in the draft argmax.
5. `advance_kv_pos(1)` after the step (`mtp_qwen.rs`).

After drafting: `ms.draft_tokens`, `total_drafted += k`, `verify_start_pos = session.pos`, phase `ReadyToVerify`, `on_spec_draft_complete` (`state.rs`). In the Qwen driver arm draft is followed in the SAME tick by verify (single or batched) for the sessions just drafted (`state.rs`); `spec_verify_actions` from the scheduler cover sessions left in `ReadyToVerify` from an earlier tick (`state.rs`). Draft and verify transitions: `scheduler.rs`.

### 3.5 Verify (`step_spec_verify`, `state.rs`; batched `state.rs`)

1. `verify_tokens = [last_confirmed] ++ draft_tokens`. `ensure_paged_block_capacity(session.pos + M)`. `mask_eos = (generated_so_far < 4)` is hard-coded (`state.rs`).
2. `fast_batched_verify_qwen` (`verify.rs`): a true seq_q = M forward, not a loop over decode steps. `m == 1` short-circuits to `decode_step_fast`. GDN per-token state snapshots go to the driver-owned `GdnPertokPool` slot = the session's `scratch_index`. Returns the per-position argmax and the per-position post-`output_norm` hidden states (`verify.rs`). `session.pos += M`.
3. Accept: for `i < k`, `verify_ids[i] == draft_tokens[i]` extends the prefix; the first mismatch gives `bonus = verify_ids[i]` and stops; if all match, `bonus = verify_ids[k]` (`state.rs`).
4. Rollback when `accepted + 1 < M`: `rollback_gdn_to_committed(pool, scratch_index, session, verify_start_pos, accepted)` copies the GDN state and conv-state snapshot of row `accepted` back and sets `session.pos = verify_start_pos + accepted + 1` (`session_cache.rs`; call at `state.rs`). It requires `gdn_pertok_pool.m_cap() >= M`, otherwise the request is errored. It returns 0 without touching `session.pos` if the bf16 GDN shadows are empty or `m_cap == 0` (`session_cache.rs`). UNVERIFIED: whether that state is reachable for any supported model.
5. MTP KV: `kv_pos = mtp_kv_checkpoint + accepted + 1` (`state.rs`, batched). Entries written by drafting steps `0..=accepted` are kept; later ones are dropped (overwritten next round). Entries from chained steps >= 1 were computed from the head's own hidden, not the main hidden, and are not rewritten.
6. Emit accepted drafts then the bonus (`emit_token_text`), pushing to `ms.generated` and `slot.generated_history`; stop on EOS (`stop_on_eos`). The bonus token passes through `take_forced_think_close` (thinking-budget injection point). Carry: `last_confirmed = bonus`, `last_hidden = verify hidden at the bonus row`, `draft_tokens` cleared, phase `ReadyToDraft`, `on_spec_verify_complete` (`state.rs`).
7. Counters: `total_accepted += accepted`; `rounds_step0_survived` if `accepted >= 1`; `rounds_step1_survived` if `accepted >= 2`; `rounds_total += 1`. Single-session verify also bumps `m5_cycles` and `m5_verify_ms_total` (`state.rs`); the batched verify does not.

Batched (N sessions, N x M) kernel structure is documented in `continuous-batching.md` sections 3.4 and 3.6.

### 3.6 Legacy blocking bypass (`run_mtp_speculative_qwen`, `state.rs`)

Runs prefill, drafting and verify inline on the driver thread through `generate_speculative_soa` (`generate.rs`), without registering with the scheduler. Round structure matches 3.4/3.5 (`generate.rs`): chained draft with the preloaded seed token in `argmax_out[7]` (needs `k < 8`, `LAIATH_MTP_CHAINED_DRAFT != 0`), `fast_batched_verify`, GDN rollback via snapshots (`LAIATH_FAST_ROLLBACK=0` selects a checkpoint + replay path), `kv_pos = checkpoint + accepted + 1`. It also does radix lookup/insert (`mtp_filled: true`, `state.rs`), image splice, and thinking-budget as stream-only (no KV injection, `state.rs`). The doc comment at `generate.rs` ("interleaved verify ... no rollback") is stale; the code uses batched verify with snapshot rollback.

## 4. Eligibility and fallback

| Condition (all hold) | Result | Site |
|---|---|---|
| `LAIATH_MTP_SCHEDULER != "0"`, `mtp_mode != Disabled`, no grammar (`grammar.kind` extra), `mtp_scratch_pool` exists, request extra `engine.disable_mtp` not set, not OSCAR KV (`LAIATH_KV_FORMAT=oscar_int2` unless `LAIATH_OSCAR_MTP=1` and `LAIATH_OSCAR_FUSED_DECODE=1`), and `pool.acquire()` returns a slot | scheduler MTP slot (`MtpSlotState`) | `state.rs` |
| else, no pool slot AND head and legacy scratch present AND no grammar / `disable_mtp` / OSCAR AND `mtp_mode.pool_size() <= 1` AND images `<= MAX_IMAGES_PER_REQUEST` | legacy blocking bypass (log `mtp_legacy_bypass_entered`; DropKV skipped with `DROPKV_SKIP ... reason=mtp-bypass`) | `state.rs` |
| else with a head loaded | plain AR, log `mtp_not_used_ar_fallback` with reason (`scheduler_disabled_env`, `needs_grammar`, `request_disabled_mtp`, `oscar_kv`, `images_over_cap`, `no_scratch`, `pool_exhausted_or_concurrent`) | `state.rs` |

Consequences of the pool sizing (code reading, runtime behavior UNVERIFIED): the pool has `max_concurrent` slots (1 at `max_concurrent == 1`), a slot is held until `finalize`, and `handle_open` runs for every submitted request before scheduler admission. A request opened while all slots are taken therefore falls to the legacy bypass at `max_concurrent == 1` (blocking the driver thread for its whole generation) and to AR at `max_concurrent >= 2`. The API layer has no `max_concurrent` gate (`laiath-api/src` has none outside the CLI plumbing).

Batching eligibility (draft needs `permits_batching`; verify needs equal M, no grammar, `gpu_cache`, `!cb_disabled`, N capped at 16; falls back to per-session on any `Err`) is in `continuous-batching.md` section 4.

## 5. Lifecycle

- Create: `handle_open` acquires the pool slot and builds `MtpSlotState` with `draft_size = qwen_mtp_draft_size()` (`state.rs`; slot `is_speculative`, `state.rs`).
- Per round: draft -> verify -> emit, as above. Cancel is checked when each action is dispatched (`state.rs`).
- Finish: `on_spec_verify_complete` returns true on EOS / `max_new_tokens`; `finalize` releases the MTP pool slot and writes the feature trace (`state.rs`). Emitted `mtp_step_accept_rate` tracing event (rounds, step0/step1 survival and rates, `draft_size`) when `rounds_total > 0` (`state.rs`).
- Pool slot `release` resets `kv_pos` to 0 (`pool.rs`).

## 6. Interactions

| Feature | Behavior | Evidence |
|---|---|---|
| Continuous batching | batched draft (`Concurrent` mode) and N x M verify | `state.rs`, `continuous-batching.md` |
| Grammar | grammar requests never use MTP (AR path) | `state.rs` |
| Radix prefix cache | admission-time hit replays the MTP suffix (3.3 item 3); per-chunk shared-KV skip (3.3 item 4); legacy bypass inserts `mtp_filled: true` entries; see `radix-attention.md` | `state.rs` |
| DropKV | allowed only for a loaded Qwen MTP head on the scheduler path with `max_concurrent == 1` and bf16 KV (`dropkv_validate`); rounds run at cycle boundaries (`ReadyToDraft`) and move MTP KV rows in step with FA KV. The legacy bypass cannot evict. See `dropkv-kv-eviction.md` | `dropkv_gate.rs`, `state.rs`, `dropkv_round.rs` |
| OSCAR KV | MTP off unless opt-in (3 env conditions above) | `state.rs` |
| DFlash2 / DSpark | mutually exclusive with MTP at init | `lib.rs` |
| Vision | images allowed on the scheduler path; legacy bypass accepts up to `MAX_IMAGES_PER_REQUEST` images (M-RoPE delta is added to draft RoPE positions) | `state.rs`, `mtp_qwen.rs` (`mrope_delta` added to draft RoPE position) |
| Thinking budget | forced `</think>` replaces the bonus token on the scheduler path (KV-exact); stream-only on the bypass | `state.rs` |
| `engine.disable_mtp` request extra | per-request AR fallback | `state.rs`; OpenAI request `extras` map, key `engine.disable_mtp` (`laiath-api/src/protocol/openai/schema.rs`) |

## 7. Config

| Control | Default | Read at |
|---|---|---|
| `--mtp-gguf <path>` | sibling `<stem>-MTP.gguf` if present, else the embedded NextN block | `laiath-api.rs:mtp_gguf; `lib.rs` |
| `--no-mtp` (also sets `LAIATH_NO_MTP=1`, which also blocks the embedded head) | off | `laiath-api.rs:no_mtp; `lib.rs` |
| `--mtp-draft-size k` / `LAIATH_MTP_DRAFT_SIZE` (env wins; clamp 1..=8; documented as the Qwen scheduler path knob) | 2 | `laiath-api.rs:mtp_draft_size`; `state.rs`; legacy bypass uses the same function (`state.rs`) |
| `--max-concurrent` | 4 | selects mode, section 3.2 |
| `LAIATH_MTP_MODE=concurrent\|single` | by `max_concurrent` | `pool.rs` |
| `LAIATH_MTP_SCHEDULER=0` | on | `dropkv_gate.rs`, `state.rs` |
| `LAIATH_OSCAR_MTP=1` (+ `LAIATH_OSCAR_FUSED_DECODE=1`) | off | `state.rs` |
| `LAIATH_MTP_FAST_DRAFT=0` (disable fast draft kernels) | on | `mtp_qwen.rs` |
| `LAIATH_MTP_BATCHED_PREFILL=0`, `LAIATH_MTP_BATCHED_PREFILL_MIN_M` | on, 65 | `mtp_qwen.rs` |
| `LAIATH_MTP_CHAINED_DRAFT=0`, `LAIATH_FAST_ROLLBACK=0` | on, on (bypass only) | `generate.rs` |
| `LAIATH_MTP_RADIX_HIT_DISABLE=1` (bypass: force cold prefill) | off | `state.rs` |

Debug-only envs: `LAIATH_MTP_DEBUG`, `LAIATH_MTP_DIAG`, `LAIATH_MTP_PROFILE`, `LAIATH_MTP_PHASE`, `LAIATH_MTP_SWAP`, `LAIATH_MTP_SKIP_DECODER`, `LAIATH_DUMP_MTP`, `LAIATH_DUMP_MTP_VS_AR` (`state.rs`).

## 8. Observability

Per-request, in the response body `laiath_metrics.features` (struct `FeatureTrace`, `laiath-api/src/engine.rs`; mapping `engine.rs`; the OpenAI handler attaches `laiath_metrics` at `protocol/openai/handler.rs`):

| Field | Meaning |
|---|---|
| `m5_mtp_drafted`, `m5_mtp_accepted` | scheduler path: `ms.total_drafted` (+k per draft) and `ms.total_accepted`; legacy bypass: `stats.total_drafted/accepted`; both `0` for a request that ran AR on this path (finalize uses `unwrap_or((0,0))`, `state.rs`). The `u32::MAX` "MTP disabled" sentinel that maps to `null` (`engine.rs`) is not produced by `state.rs`. |
| `m5_mtp_step0_survived`, `m5_mtp_step1_survived` | rounds with `accepted >= 1` / `>= 2` (`state.rs`) |
| `m5_cycles`, `m5_draft_ms_total`, `m5_verify_ms_total` | cycles and wall ms; `m5_cycles` and `m5_verify_ms_total` are bumped only by the single-session verify (`state.rs`), `m5_draft_ms_total` by MTP prefill and both draft paths; all 0 on the legacy bypass (`state.rs`) |
| `m3_batched_draft_steps` | +1 per Qwen batched draft dispatch (`state.rs`) |
| `m3_decode_steps_total`, `m3_batched_decode_steps` | +1 per verify round; `m3_batched_decode_steps` also +1 for any verify with M >= 2, batched or not (`state.rs`) |

Log lines (stderr via `eprintln!`, verbatim prefixes): `[mtp] Loading MTP head from ...` (`mtp_qwen.rs`), `[mtp_prefill] Built MTP KV cache: N positions in Mms (...)` (`mtp_qwen.rs`), `[mtp_prefill_batched] Built MTP KV cache: ...` (`mtp_qwen.rs`), `[mtp_spec] chained_draft=... k=...` once (legacy bypass, `generate.rs`). With `LAIATH_MTP_DIAG` (legacy bypass only): `[mtp_diag] round: drafted=k, accepted=a, bonus=t, total_accepted=x/y (p%)` per round (`generate.rs`) and a final `[mtp_diag] avg tokens/round (accept+1) = ...` line (`generate.rs`, printed when `n_rounds > 0` but note `n_rounds` is only incremented under `LAIATH_MTP_PROFILE`, `generate.rs`; UNVERIFIED in practice).
Structured tracing events: `mtp_scratch_pool_init`, `mtp_scratch_pool_alloc_failed`, `mtp_embedded_loaded`, `mtp_embedded_load_failed`, `mtp_legacy_bypass_entered`, `mtp_not_used_ar_fallback`, `mtp_prefill_skipped_shared_kv`, `mtp_step_accept_rate`, `mtp_batched_verify_wall`, `mtp_radix_reuse_eligible`, `mtp_radix_hit_disabled`, `mtp_radix_insert` (all in `state.rs` / `lib.rs`).

Prometheus: no MTP acceptance counters in `laiath-api/src` (grep for `laiath_mtp`, `mtp_accept`, `spec_accept` finds none). The only MTP presence on `/v1/metrics` is the VRAM tag `mtp` (`memtrace.rs`; tag list in `laiath-api/tests/metrics_surface_test.rs`).

## 9. Limits

- Sampled, logprobs and stop-string requests are served by the single-session bypass (`--max-concurrent 1`) and by the scheduler arm (`--max-concurrent` above 1; issue 375). A sampled request (temperature > 0) builds its posterior with `laiath-sampling` `sampled_accept` (the AR sampler, seeded per request) over the verify logits, and draws the first token from the prefill row the same way; logprobs come from that run, or for a greedy request from the verify rows (`spec_decode/verify_rows.rs`). Stop tokens (all eos-like ids) and `max_tokens` are cut inside the accepted run; a stop-string match cancels the request, which the bypass reads once per emitted token and the scheduler once per round. Each served request prints `SPEC-DONE req=<id> path=qwen_mtp finish=<stop|length|cancelled> tokens=<n> drafted=<d> accepted=<a>`, with ` batch=<b>` appended on the scheduler arm.
- At MTP pool size 1 the two arms stay split (`qwen_mtp_sched_kind_ok`): a greedy request without logprobs takes the scheduler arm and every other kind the bypass. With `--priority-scheduling` (on by default for Qwen3.6-35B-A3B) and a scheduler MTP route the bypass is skipped, so the scheduler arm takes every kind. A request no arm takes runs on AR and the engine prints `SPEC-ROUTE req=<id> path=qwen_mtp route=ar reason=<sampling|logprobs>`, for example when no MTP slot is free (`speculative-request-kind-routing.md`).
- No per-token `max_new_tokens` check inside a Qwen verify round: all `accepted + 1` tokens are emitted, then the scheduler cap is evaluated (`state.rs`, `scheduler.rs`); the seed token from MTP prefill is not counted in the scheduler's `generated_tokens`. So a request can stream up to `k` (+1) tokens past `max_new_tokens`. UNVERIFIED whether a downstream layer truncates.
- EOS masking in verify is fixed at the first 4 generated tokens (`state.rs`).
- Draft depth `k` is process-wide (env/CLI), not per request. `k` must be `< 8` for the legacy bypass's chained draft path (`generate.rs`); on the scheduler path `k <= 8` uses `argmax_out[0..8]`.
- The batched-draft fast path needs Q4_0-SOA heads (`continuous-batching.md` 3.6). Mixed-quant embedded heads draft per session on the slow path.
- Batched verify / cascade limits: `continuous-batching.md` section 8.
- Overflow requests at the pool boundary (section 4): bypass at `max_concurrent == 1`, AR at `>= 2`.
- Draft-head KV positions written by chained steps >= 1 use the head's own hidden, not the verified main hidden (3.5 item 5); this is a quality (acceptance) property, not a correctness one, since verification decides every emitted token.

## 10. Tests

Existing files only:
- `laiath-core/tests/cb_batch_n_m_draft_paged_equiv_test.rs` (batched draft argmax == per-session chained, paged KV; `--ignored`, needs GGUFs + GPU)
- `laiath-core/tests/cb_batch_n_m_verify_paged_equiv_test.rs`, `cb_batch_n_ud_equiv_test.rs`
- `laiath-engine-base/tests/qwen_verify_parity.rs` (batched N-session verify vs solo), `qwen_verify_m_invariance.rs` (verify row-count invariance vs AR)
- Unit tests: `pool.rs` `permits_batching_tests`; `state.rs` `mtp_fallback_reason_rows`
- Scripted: CI profile `workloads/ci-profiles/Q4_K_M-MTP.json` (`--mtp-gguf ... --max-concurrent 1 --max-ctx 4096`)
- There is no committed test that exercises grammar + MTP routing or the rejected-draft rollback end to end beyond the equivalence tests above.

## 11. Hadamard-rotated trunk (Bonsai 27B PTQ1_0)

Ternary Bonsai 27B stores its trunk in a blockwise Hadamard basis (`hadamard-rotated-weights.md`, PTQ1_0 type 143). Its embedded head (`blk.64.nextn.*`, all Q4_0) is unrotated and shares the rotated type-143 `token_embd` / `output` with the trunk. The path below reuses the dense embedded load of the Qwen3.8-27B head and adds rotation at every point where the draft touches a 143 tensor. Greedy output equals AR token for token; verification decides every emitted token.

- **Load.** `embedded_mtp_allowed` admits an embedded head on a rotated trunk (`laiath-engine-base/src/lib.rs`). The companion head (`--mtp-gguf`) stays refused for a rotated trunk; no companion head is rotated.
- **Draft embedding.** The draft embed sites use `embed_lookup_rot(.., embed_inverse_signs())` (`utils.rs`; the 143 arm dequantises and rotates). On device, dtype 143 has its own gather: a 143 row gather into an f32 buffer followed by the existing Hadamard rotate, with no host round trip per step. The host helper (`mtp_draft_embed_row`) is the oracle and the fallback when the device branch returns non-zero. The draft embedding never reaches the verified output, so it affects acceptance only.
- **Draft LM head.** Each draft LM-head site (single, batched, skip-LM) rotates a copy of its normed input before the 143 output matvec (copy-then-rotate, `rotate_into_scratch`); the unrotated normed buffer stays untouched.
- **Verify route.** For M >= 2 the default is one batched trunk pass inside row-invariant, decode-order mode, with rotation arms in GDN, FA, LM head and a multi-row 143 matvec, so each row equals the seq=1 decode. The sequential route (`LAIATH_ROT_VERIFY_SEQ=1`, or when the batched preconditions fail: pool rows, f32 state, `dropkv_ring`) loops `decode_step_fast` per token and stops at the first mismatch; it is lossless by construction and serves as the oracle. Each fallback prints one decision echo. `batched_verify_n_sessions_m_qwen` still returns `Err` on a rotated trunk.
- **Rollback.** Batched route: the per-token f32 snapshot rollback (pool `conv_f32` rows restore the conv state). Sequential route: a one-shot `GpuSessionCache::seq_verify_executed` field set only on an early break; `rollback_gdn_to_committed` consumes it, sets `session.pos = verify_start_pos + commit_idx + 1` and copies nothing (`commit_idx` equals the executed index on the only caller path, `step_spec_verify`).
- **Scheduler guard (D8) lifted.** The three batched spec sites in `state.rs` (verify, draft, chained verify) now admit a rotated model when `rot_batch_supported` (qwen35 dense rotated layout): rotated batched verify is one fused N x M `batched_rot_n_m_qwen` call with ragged M per session, per-session rollback (pool snapshot at the accepted count, `rollback_gdn_to_committed`), and `batched_verify_n_sessions_m_qwen` routes the rotated case to it instead of returning `Err`. The 12-10 echo `MTP batched spec skipped: Hadamard-rotated model` is no longer printed, and the 12-10 V07 case (`concurrent`, skip echo) is superseded. Unrotated models keep the equal-M filters and the k0-outlier drop. See `continuous-batching.md` section 10.
- **Draft cap (C-CAP).** `batched_draft_cap(k0, think_cap, max_tokens_left) = min(k0, think_cap, max_tokens_left.saturating_sub(1))` (`state.rs`; `think_cap` from `think_close_draft_cap` for that session). Rotated sessions with k_s >= 1 draft together at k0 = max k_s and each draft list is truncated to k_s (MTP KV rollback and `total_drafted` use the truncated k_s); sessions with k_s = 0 skip the draft and join the verify as M=1 rows. A single drafting session uses `step_spec_draft`.
- **Draft loop (D6a, admitted).** On the Bonsai dense MTP head the batched draft is not one batched pass: `batched_mtp_draft_step_n_sessions` drafts each rotated session through the solo draft functions (per-session loop, `mtp_qwen.rs`), so draft rows equal solo by construction. It is counted per session per draft step as `draft_loop` and in `seq_fallback` on the `rotated batched counts` line (`seq_fallback - draft_loop` counts only real fallbacks). The one batched dense draft pass (D11, case fe-path-cb-spec-batched-draft) is left to later performance work, which sets `draft_loop` to 0.
- **AR fallback.** Unchanged: grammar, `disable_mtp` and `LAIATH_NO_MTP` keep the scheduler MTP path off.
- **Perf levers for later performance work.** (1) Host gather: the 143 draft embed falls back to the host helper when the device branch is unavailable; keep it on the device path. (2) Batched rotated verify: fuse rotation into the batched matvec, and the rotated batched verify itself now exists (D8 lifted); the remaining lever is the one-pass batched dense draft (D11). The Q4_0-SOA fast draft path does not apply to this head.
