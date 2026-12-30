---
feature_id: dflash-speculative-decoding
feature_name: DFlash Speculative Decoding (DFlash1 driver, DFlash2; shared draft network)
status: IN_PROGRESS
last_reviewed: 2026-12-23
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Feature: DFlash-family Speculative Decoding

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`dflash.rs (draft)` = `laiath-engine-base/src/model/drafts/dflash.rs`;
`dflash.rs (driver)` / `dspark.rs` / `dflash2.rs` = `laiath-engine-base/src/spec_decode/*.rs`;
`weights_dflash.rs` = `laiath-engine-base/src/model/weights_dflash.rs`;
`lib.rs` = `laiath-engine-base/src/lib.rs`; `state.rs` = `laiath-engine/src/state.rs`;
`config.rs` = `laiath-engine-base/src/model/config.rs`;
`weights_dspine.rs` = `laiath-engine-base/src/model/weights_dspine.rs`; `draft_kind.rs` = `laiath-model/src/draft_kind.rs`;
`laiath-api.rs` = `laiath-api/src/bin/laiath-api.rs`.
See also `model-forward-contract.md` for the target forwards (prefill, verify) these drivers call and the state each owns.
DSpark has its own doc, `dspark-speculative-decoding.md` (split out 2026-10-27); it shares the draft network in section 3.1.

## 1. Summary

- "DFlash" in this repo is one shared draft network (`dflash_forward`, `dflash.rs (draft)`) driven by three different round loops (DFlash1 and DFlash2 here, DSpark in `dspark-speculative-decoding.md`). All three share the round shape: the draft proposes a block of tokens in ONE parallel forward (mask slots, non-causal cross-attention over target tap hiddens), the target verifies the block in ONE forward, and the longest prefix where `draft_ids[i] == posterior[i]` is accepted plus one bonus token (`posterior[accept_len]`). For a greedy request the posterior is the argmax of each verify row; on the DFlash2 and DSpine paths a sampled request builds it with the AR sampler (section 4.1). DFlash1 is greedy only.
- **DFlash1 driver** (`dflash_generate`, `dflash.rs (driver)`): dense Qwen3 target (`Qwen3DenseWeights`), host-resident hidden-state buffer, used only by `laiath-bench`'s `dflash_bench` and `e2e_dflash_test.rs`. It is NOT reachable from `laiath-api` / the engine. The "Qwen3-8B + b16 draft" serving claim of the previous doc version is not wired anywhere in the server.
- **DSpark**: documented in `dspark-speculative-decoding.md` (production GDN-hybrid Qwen target, `--dspark-draft`, single session, bypasses the scheduler).
- **DFlash2** (`dflash2_generate` / `dflash2_draft_step` / `dflash2_verify_step`, `dflash2.rs`): dense `Qwen35Dense` target or `Qwen4Moe` target (solo section 12, batched section 12.2) (`lib.rs`), GGUF `general.architecture = "dflash"` draft with grouped dynamic causal conv + CandidateSelector (no markov/confidence heads), enabled by `--dflash2-draft`. `--max-concurrent 1` takes a synchronous bypass; `> 1` (or `LAIATH_DFLASH2_FORCE_SCHEDULER`, a resolved-on radix switch for a target other than Qwen4Moe and Qwen3.8-27B (`--dflash2-radix`), DropKV) takes the scheduler path with N-session co-batched draft and verify; a Qwen4Moe or Qwen3.8-27B target at mc 1 stays on the solo bypass, which serves radix itself (section 12). A Qwen3.8-27B target resolves radix on by default at any `--max-concurrent` when it fits device memory (else off; see the fit check in section 12) (`dflash2_qwen35_default_route`).
- No dedicated Prometheus metrics exist for any of the three; the only wire-level signal is `RFeatureTrace.m5_*` (section 8).

Status classification: DFlash2 IMPLEMENTED in the engine (DSpark: see its own doc); DFlash1 PARTIAL (library driver + bench + test only, no engine wiring).

## 2. Scope

| Variant | Target | Draft artifact | Entry | Concurrency | Sampling | Images |
|---|---|---|---|---|---|---|
| DFlash1 | `Qwen3DenseWeights` (safetensors) | `config.json` + `model.safetensors` dir (`weights_dflash.rs`) | `dflash_generate` (`dflash.rs (driver)`), no engine call site | single prompt per call | greedy | no |
| DFlash2 | `Qwen35Dense` GGUF, or `Qwen4Moe` GGUF (solo, section 12) | `dflash.*` GGUF (`weights_dflash.rs`) | bypass `run_dflash2_speculative_qwen_inner` (`state.rs`) or scheduler `step_dflash2_*` (`state.rs`) | bypass 1; scheduler N, co-batch width `dflash2_verify_cobatch_width` | the solo and scheduler paths serve greedy, sampled, logprobs and stop-string requests (section 4.1; exceptions for `Qwen4Moe` in `speculative-request-kind-routing.md`); an omitted temperature is greedy (laiath-api maps it to 0.0, `laiath-api/src/engine.rs`) | supported (M-RoPE threaded: `state.rs`) |

Refused/not routed to DFlash-family decode (falls to AR or MTP): grammar requests, `engine.disable_mtp` per-request flag (`state.rs`). A `Qwen4Moe` DFlash2 target also sends to AR a request with an EOS mask and, on an integrated GPU, a sampled or logprobs request, with a `SPEC-ROUTE ... path=dflash2` line (the batched `Qwen4Moe` route prints `DF2-ROUTE`). All other sampled, logprobs and stop-string requests are served (section 4.1).

## 3. Mechanism

### 3.1 Draft network (`dflash_forward`, `dflash.rs`)

Inputs: `noise_embedding [q_len, hidden]` F32 (anchor token embedding in row 0, mask-token embedding in the other rows), `target_hidden_cat` ("thc") `[ctx_len, n_extract*hidden]` holding the target's hidden state after each tap layer for every committed position, `q_len`, `ctx_len`. Output: `[q_len, hidden]` F32 (borrow of `round.out_f32`).

1. Context ingest (`ingest_ctx_rows`; called). For context rows `[valid, ctx_len)` not yet cached: `fc` projection of the tap concat, `hidden_norm` RMSNorm, then per layer `k_proj`/`v_proj`, `k_norm`, RoPE, appended into the persistent per-layer BF16 K/V cache (`DFlashCtxCache`). Slab size `round.chunk_t`; a tiny tail slab is rebalanced with the previous one. Nothing in ctx K/V depends on the noise rows, so only the newly added rows are recomputed (`valid` watermark).
2. Per layer (`for li` loop, noise rows only): input RMSNorm; optional GroupedDynamicCausalConv "prepare" (DFlash2 only); `q_proj`, `k_proj`/`v_proj` on the noise rows; per-head `q_norm`/`k_norm`; asymmetric RoPE, Q at `pos_offset = ctx_len`, K noise rows at `pos_offset = ctx_len`, ctx K rows were rotated at their own absolute positions during ingest (kernels `laiath_rope_neox_asymmetric[_invfreq]` via `yarn_rope.rs`; YaRN table used when the draft declares `rope_type = yarn`); K/V noise rows written into the cache after the ctx rows.
3. Attention is non-causal over `[win_start, ctx_len + q_len)`: if `head_dim == 256 && n_h % n_kv == 0 && (n_h/n_kv)*q_len <= 64` and `LAIATH_DSPARK_GQA_NATIVE != 0`, one `laiath_esimd_gqa_nc_native` launch reads the n_kv-head cache directly; otherwise `laiath_repeat_kv_bf16` + `laiath_gqa_attention_noncausal`. `win_start = ctx_len - (w-1)` when the draft has `sliding_window = Some(w)` (DFlash2), else 0.
4. `o_proj` (input width `n_h*hd`, not `hidden`), optional conv "finish", fused residual + `post_attn_norm`, `gate_proj`/`up_proj`, SwiGLU, `down_proj`, optional conv, fused residual + next-layer `input_norm` / final `norm`.
5. Projections run `run_proj_quant` (BF16 matmul, or Q4_K/Q6_K/Q8_0 SOA for DFlash2 / DSpark q8): M above 64 uses the oneDNN arm, otherwise the SOA GEMV arm (`dflash.rs (draft)`).

DFlash2-specific: `GroupedDynamicCausalConv` at four sites per layer (attn prepare/finish, ffn prepare/finish; kernel `laiath_dflash2_grouped_dyn_conv_{bf16,f32}`); present iff `round.conv_scratch` is Some. Host oracle for it: `LAIATH_DFLASH2_HOST_CONV=1`.

`dflash_forward_batched` is the N-session sibling used by DFlash2 only: projections, norms and SwiGLU run once at `m_total = n*q_len`; RoPE, cache transpose, `repeat_kv`, conv and ctx ingest stay per-session loops; attention is ONE `laiath_esimd_gqa_noncausal_nsess_lgrf` launch. It bails (never degrades) unless `q_len == round.max_q_len`, `n <= round.n_slots`, shape `(n_heads, n_kv_heads, head_dim) == (32, 8, 128)`, `1 <= q_len <= 8`, BF16 thc, and no `LAIATH_DFLASH_DEBUG` / `LAIATH_DFLASH2_HOST_CONV=1`.

Context cache lifetime: `reuse_ctx = true` trusts the watermark only if the thc buffer pointer is unchanged and `valid_ctx_len <= ctx_len`; the watermark is zeroed for the duration of each call and committed only on success. `invalidate_ctx_cache()` clears it per request.

### 3.2 DFlash1 round (`dflash_generate`, `dflash.rs`)

Preconditions: `block_size >= 2`, `prompt_len >= 1`, fresh session (`session.pos == 0`), `max_ctx <= session.max_context`.

1. Prefill: `dense_prefill(target, prompt, session, gpu, Some(tap layers), false)`; first token = host argmax of the prefill logits. Tap hiddens copied into a HOST `Vec<f32>` `thc_host[max_ctx*n_extract*hidden]`.
2. Each round with `start` = index of the last committed token: block = `[output_ids[start], MASK x (B-1)]`; embed on the target BF16 table (`laiath_embed_bf16_to_f32`); upload `thc_host[..ctx_len]` (`ctx_len = start + 1`) to GPU EVERY round; `dflash_forward(..., reuse_ctx = false, ...)` so the ctx cache is fully recomputed each call.
3. LM head over draft rows `1..B` only (F32 -> BF16, `laiath_onednn_matmul_bf16_batched_bt` with the target `lm_head`), full logits D2H, host argmax per row.
4. Verify: `dense_prefill(block_ids_final, ..., want = tap layers, return_argmax_ids = true)` returns per-slot argmax `posterior` and tap hiddens. Accept longest matching prefix, write accepted drafts + bonus into `output_ids`, `session.pos = start + accept_len + 1`, copy the first `accept_len + 1` tap-hidden rows into `thc_host`, `acceptance_lengths.push(accept_len + 1)`.
5. Stop: scan `output_ids[prompt_len..start+1]` for any `stop_token_ids`; post-process truncates to `prompt_len + max_new_tokens` and at the first stop token (inclusive), then strips `mask_token_id` from the whole sequence.

Mask token: nothing in `dense.rs` extends the target embedding table. `laiath_embed_bf16_to_f32` clamps any `id < 0 || id >= vocab` to token 0 (`element_wise.cpp`). `DFlashWeights::mask_token_id` is `config.mask_token_id.unwrap_or(target_vocab_size)` (`weights_dflash.rs`), i.e. one past the table when the config declares none; the e2e test overrides it to 151669 (`e2e_dflash_test.rs`, `MASK_TOKEN_ID`).

### 3.3 DSpark round

Moved to `dspark-speculative-decoding.md` section 3.3 (numbering kept so existing references still resolve).

### 3.4 DFlash2 round (`dflash2.rs`)

The verify WIDTH is `LAIATH_DFLASH2_VERIFY_WIDTH` clamped to `draft.block_size` (2..=8; default 3 for solo qwen4moe, `DF2_VERIFY_WIDTH_DEFAULT`; m-row verify kernels cover 2..8 rows; the draft still runs at `block_size` rows, `dflash2.rs`), `drafts = width - 1`; unlike DSpark there is no `+1` (`dflash2.rs`).

Draft step (`dflash2_draft_step`): anchor embedding gather; `dflash_forward(q_len = width, reuse_ctx = true, thc_relative_to_valid = windowed_thc)`; rows `1..width` cast to BF16; target lm_head over `drafts` rows and `selector_hidden_proj` GEMM -> `hp[drafts, selector_rank]`; device top-k `laiath_logprobs_topk_rows` with k = `selector_top_k` (host sort oracle: `LAIATH_DFLASH2_HOST_TOPK=1`); `hp` D2H; host `candidate_selector_select`: sequential over `drafts` positions, score of candidate = `unary + succ_cb[cand] . (pred_cb[predecessor] * hp[t])`, best candidate becomes the next predecessor. `block_ids_final = [anchor, chosen...]`. This is the point where the round is split so a scheduler can interleave sessions.

Verify step (`dflash2_verify_step`): `ensure_paged_block_capacity_self`, install BF16 tap capture (`set_extract_layers_gpu_bf16`, dst row 0 when windowed else `start`), `fast_batched_verify_qwen` at M = width, accept, commit, `rollback_gdn_to_committed(.., accept_len)`, stop scan, next phase `Done` or `ReadyToDraft`. `mean_accept_len = sum(acceptance_lengths) / rounds` (bonus-inclusive), computed once in `DFlash2SlotState::finalize`.

Batched siblings `dflash2_draft_step_batched` and `dflash2_verify_step_batched` run one `dflash_forward_batched` / one `batched_verify_n_sessions_m_qwen` per co-batch group; selector and accept logic stay per-session host loops.

Windowed thc: `thc_gpu` is a BF16 buffer of `chunk_t + width` rows, not `max_ctx`; each prefill chunk (or verify round) writes its rows at local row 0 and `dflash_ingest_ctx` (`dflash.rs (draft)`) moves them into the persistent K/V cache (`state.rs`).

Bypass (`state.rs`): pre-flight over-commit guard `live_before_thc + thc_gpu_bytes + 1 x headroom(2048 MB default, LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB) > 0.95 x device global mem (or LAIATH_SAFE_USM_MB)` -> admission rejection before allocation; chunked prefill with per-chunk `dflash_ingest_ctx`; `DFlash2GenerateConfig.windowed_thc = true` so `dflash2_generate` does not re-invalidate the primed cache (`dflash2.rs`); round loop is the Phase stepper (`dflash2.rs`); committed tokens are emitted round by round through the spec emitter, and the loop reads the cancel flag once per round (section 4.1); a failed round returns `finish_reason = Error` (`state.rs`).

Scheduler path (N > 1, force-scheduler): admission acquires a `DFlashScratchPool` slot and a windowed `thc_gpu` (`state.rs`); `seed_dflash2_slot` builds `DFlash2SlotState` from the finished prefill, emits `first_token` explicitly and registers it with the scheduler; each tick runs `step_dflash2_verify` then `step_dflash2_draft`, grouping eligible slots by `dflash2_verify_cobatch_width`; tokens stream per round, clamped to `stop_hit` and `max_new_tokens`; cancel is checked per tick; a device-level fault aborts the remaining groups and recovers queues. Scheduler batching of the verify forward itself is described in `docs/features/continuous-batching.md`.

### 3.5 DSpine (AR path)

DSpine is a second GGUF draft kind (`general.architecture = "dflash"`, `dflash.attention.causal = true`, no `dflash.selector_rank`) for the Qwen3.8-27B (Qwen3.6-27B dense) target, selected by `--dspine-draft`. It is an option alongside DFlash2 under the same feature id; no layering change. Stage S1 (historical) landed the load, the gates and the AR route only, with no draft forward and no verify round; S2 added the speculative path.

1. Classification: `draft_kind.rs:classify_dflash_draft` returns `draft_kind.rs:DflashDraftKind` (`DSpine`, `DFlash2` or other); `laiath-api.rs:draft_flag_check` rejects a DFlash2 file under `--dspine-draft` and a DSpine file under `--dflash2-draft` before engine init.
2. Config: `weights_dspine.rs:DSpineConfig` parses the metadata (causal true, 5 x true sliding-window pattern, corrected target layers `[1, 16, 31, 46, 61]`, mask token below target vocab, no `dflash2` selector/conv keys, no `dspine.*` metadata) against `weights_dspine.rs:DSpinePinned`.
3. Tensors: `weights_dspine.rs:validate_dspine_tensors` checks the exact 73-name set, shapes and dtypes; `weights_dspine.rs:DSpineWeights` loads them (sycl-gated); the engine echoes `DSPINE_LOADED` at init.
4. Init gate: `config.rs:dspine_init_gate`, precedence MTP > DFlash2 > DSpark > arch; each error starts `DSPINE_REFUSED <reason>:` and names the flag to drop.
5. Route: `config.rs:dspine_route` decides between the speculative path and AR (section 3.5.1, item 3); the request-open site (`state.rs:dspine_weights` guard) logs one `DSPINE_ROUTE req=<id> route=<spec|ar> reason=<r>` line. With `--dspine-draft` unset nothing changes (AR = draft-off).

#### 3.5.1 DSpine spec_solo (N=1 speculative round)

Stage S2 replaces the S1 `spec_pending` route with a live speculative path for one greedy session (MTP off).

1. Round: each round is draft -> serial refinement -> verify. `dspine.rs:dspine_draft_step` runs the draft forward (`dspine.rs:dspine_forward`: block-causal attention over the last 8192 context positions, flat 1-D rope) from the bridge rows of the target taps, then refines the block serially against the head tables built once at load by `dspine.rs:DSpineTables::build` (dequantised Q6_K head rows; init refuses a chain whose `first_exact` is not `n_layers - 1`). `dspine.rs:dspine_verify_step` verifies the block in one target forward at width 16 by default; `--dspine-width` selects 4, 8, 12 or 16 (`laiath-api.rs:dspine_width_arg`, `dspine_ref.rs:dspine_width`, `REngineConfig.dspine_width`). The last round of a request uses `dspine_ref.rs:dspine_round_width` (`min(width, remaining + 1)`). The verify runs under `laiath/crates/laiath-engine-base/src/model/utils.rs:RowInvariantMultiM`, which turns the m>15 wide DPAS GEMV arm off so a 16-row verify takes the <=15-row SOA split and each row equals decode (byte equality with AR; costs the wide-arm speedup at m = 16). Verify rows that predict the first `LAIATH_EOS_MASK_MIN_TOKENS` (default 4) generated tokens are EOS-masked like AR (`dspine_ref.rs:dspine_eos_masked_rows`, re-pick by `dspine_argmax_excluding`; the logprobs of those rows also exclude EOS).
2. Rollback rule: after every verify the target KV length, `session.pos`, the GDN committed position and the draft context `valid_ctx_len` equal the committed length (accepted rows + 1; the bonus token is not consumed). `dspine.rs:dspine_verify_step` calls the GDN rollback and sets the context watermark; `dspine_ref.rs:dspine_cut` cuts stop tokens and the `max_tokens` budget inside the accepted run, so nothing past a stop is emitted and no `</tool_call>` terminator leak follows.
3. Routing: `config.rs:dspine_route` returns `DSpineRoute::Spec` or `DSpineRoute::Ar(reason)` with precedence `grammar` > `disable_mtp` > `slot_busy`; the request's temperature does not change the route, so sampled requests are served on the speculative path (issue 375). The admission block in `state.rs` echoes `DSPINE_ROUTE req=<id> route=<spec|ar> reason=<r>`: the word for a spec route is `greedy` also for a sampled request; video requests go to AR (`video_unverified`, `state.rs:dspine_open_decision`). The same rule applies at every `--max-concurrent`.
4. Scheduler: one DSpine slot at a time. The slot is taken at admission and released at finalize, also on cancel and error (`state.rs:step_dspine_draft`, `state.rs:step_dspine_verify`; gate rows in `state.rs:dspine_slot_tests`). With `--priority-scheduling=false` a busy slot sends the request to AR with `slot_busy`; with priority scheduling on (`--priority-scheduling`; the default only for Qwen3.6-35B-A3B, so off by default for the DFlash/DSpine targets) the slot is taken at the first prefill action instead (the route ignores pool occupancy) and a failed take is an `Error` (`spec_set_take_failed`), never AR. AR slots never read DSpine scratch. A spec slot reads radix at admission with the reuse boundary capped outside the draft window, and the replayed window rows are ingested into the draft ctx.
5. Streaming, cancel, logprobs: tokens stream once per accepted round, clamped by the cut, and cancel is handled per tick like the scheduler path. Logprobs come from the verify logits rows of the emitted tokens, not from the draft; masked rows follow the EOS rule of item 1. A sampled session (temperature > 0) copies its own verify rows to the host and builds its posterior with the AR sampler (section 4.1); its logprobs come from that run and the batched device logprobs step skips it, while greedy sessions in the same round keep the argmax path. A stop string is matched by the API, which cancels the request; the cancel read releases the slot. A served request prints `SPEC-DONE ... path=dspine` at finalize (section 4.1).
6. Chunked prefill and long context: the taps of each prefill chunk enter the draft context (`dspine.rs:dspine_ingest_ctx` in the draft file, through the `state.rs` prefill tap capture), so chunked and one-pass prefill give the same context; a prompt longer than 8192 drafts over the last 8192 positions (`dspine.rs:dspine_forward`, `window_rows`).
7. Images: the target uses its M-RoPE positions; the draft uses the flat 1-D positions (`[64, 0, 0, 0]`), so an image request is served on the spec route.
8. Echo lines: `DSPINE_SPEC width=.. tables=.. table_bytes=.. table_ms=..` at engine init (`lib.rs`); per request `DSPINE_ACCEPT req=.. rounds=.. mean_accept=.. pos=<15 per-position accept rates> width=.. ctx=.. win_start=.. finish=.. cut=<i>/<a>|-` at finalize (`state.rs`); with `LAIATH_DSPINE_STATE_CHECK=1` also `DSPINE_STATE req=.. rounds=.. ok=1` (`dspine.rs:dspine_verify_step`).
9. Host references and tests: `dspine_ref.rs` holds the host references (`bridge_rows`, `tables_rows`, `refine_rows`, `accept_cut_rows`); GPU parity is `laiath-core/tests/dspine_s2_gpu_parity_test.rs`.

#### 3.5.2 DSpine batch path (co-batched AR and speculative)

Stage S3 lets N sessions share one DSpine engine: N co-batched speculative rounds on the scheduler path, with AR requests in the same tick.

1. Slot pool: `state.rs:DspineSlotPool` holds `max_concurrent` slots (`try_take` takes the lowest free index, `release` is idempotent). Admission takes a slot, finalize releases it, so sessions join and leave between rounds; `slot_busy` is the AR reason only when every slot is held and priority scheduling is off (`--priority-scheduling=false`); with priority scheduling on (`--priority-scheduling`; the default only for Qwen3.6-35B-A3B, so off by default for the DFlash/DSpine targets) the slot is taken at the first prefill action and a failed take is an `Error` (`spec_set_take_failed`). The per-slot scratch is allocated at engine init and counted in the `DSPINE_SPEC` line; `lib.rs:dspine_slot_count` gives the slot count. When the slots plus the minimum KV pool do not fit, init exits with `DSPINE_INIT_BUDGET ... fit=0`.
2. Batched draft: `dspine.rs:dspine_forward_batched` (draft file) runs all co-batched sessions as one `[n*16, H]` forward (one attention launch over n sessions, each over its own context window); `dspine.rs:dspine_draft_step_batched` (driver file) adds one target-head call, one top-k call and one refine call over n*15 rows. Each session's context ingest stays its own. The S2 solo functions stay as the N=1 oracle.
3. Fused verify: `dspine.rs:dspine_verify_step_batched` verifies every ready session at the common width through one `laiath/crates/laiath-engine-base/src/model/forward/qwen/verify.rs:batched_verify_n_sessions_m_qwen` call, then runs the per-session tail (accept, `dspine_cut` with that session's `remaining`, commit, GDN rollback to the committed position). The group is every ready slot regardless of `remaining` (`dspine.rs:dspine_cobatch_group`); a session near `max_tokens` is verified at the full width and cut afterwards.
4. Co-batch width rule: the width is `max_concurrent`; there is no separate cobatch-width flag and no copied cap.
5. Radix with draft-context replay: a spec slot reads and inserts radix pages. The reuse cap and the GDN snapshot ladder use the draft reuse window (the DFlash2 path is unchanged), and the radix-hit replay ingests the replayed window into the draft context.
6. TurboQuant KV is refused: DSpine + TurboQuant KV (`--kv-cache-dtype turboquant_*` with `--dspine-draft`) is refused at init for every N by `config.rs:dspine_init_gate` (`DSPINE_REFUSED turboquant`), because the fused verify in verify.rs has no TurboQuant KV path.
7. Tests: GPU binaries `dspine_s3_cb_verify_equiv_test.rs` (`cb_verify_equiv_matrix`, `cb_verify_launch_count_constant`, `cb_verify_above_fa_cap`, `cb_verify_rollback_mixed_accept`, `cb_verify_wide_rows`), `dspine_s3_cb_draft_parity_test.rs` (`cb_draft_attn_parity`, `cb_draft_bridge_refine_parity`, `cb_draft_step_equals_solo`, `cb_draft_launch_count_constant`) and kernel row tests `dspine_s3_kd_nsess_ult.rs`; host tests `cobatch_group_rows`, `padded_width_cut_rows`, `dspine_slot_count_rows`, `dspine_init_gate_rows`, `slot_pool_rows`
8. GDN state is f32: the GDN recurrent state is f32 on every default path and engine (solo decode/prefill, fused verify, batched AR). `gdn_forward_batched_n_sessions` errors on rc != 0. An f32 kernel rc == -1 is an error on every f32 path (`gdn_recurrence_dispatch`, `batched_verify_n_m`), never a bf16 fallback. The bf16 recurrent shadow is derived only (`gdn_bf16_state_stale`, `resync_gdn_bf16_shadow`, `gdn_flush_plan`); the conv tail stays bf16 (exact storage of bf16 rows). Non-f32 debug paths, not default: `LAIATH_GDN_BF16_STATE=1` (prefill bf16 carrier) and `LAIATH_GDN_VERIFY_F32STATE=0` (bf16-carrier verify).
9. No cascade round: a DSpine engine runs no cascade round on the verify leg or the AR leg (`lib.rs:dspine_cascade_allowed`, and the cascade predicate in `verify.rs`). The reason: the cascade splits the shared prefix at a fixed chunk that no solo decode ladder reproduces, so AR identity would not hold on a shared radix prefix. Other engines (DFlash2, DSpark, MTP) keep the cascade.

## 4. Eligibility, init refusals and fallbacks

| Check | Where | Result |
|---|---|---|
| `--dflash2-draft` with an MTP head or with DSpark | `lib.rs` | init error (DSpark side: `dspark-speculative-decoding.md` section 4) |
| `--dflash2-draft` on a target that is neither `Qwen35Dense` nor `Qwen4Moe`; on `Qwen4Moe` with an invalid `LAIATH_DFLASH2_CAPTURE` (section 12) | `lib.rs` | init error |
| draft loaded but no `selector_hidden_proj`, or missing `selector_rank`/`selector_top_k` | `lib.rs` | init error |
| DFlash2 `block_size` outside `[2, 8]` | `lib.rs`, `dflash2.rs` | init error |
| `--dflash2-cobatch-width > 8` (explicit) | `lib.rs` | init error; default `min(max_concurrent, 4)` |
| DFlash2 draft load / pool / shared-scratch allocation fails | `lib.rs` | soft: logged, engine runs WITHOUT DFlash2 |
| `--dflash2-draft` GGUF not `general.architecture == "dflash"` with `dflash.selector_top_k` | `laiath-api.rs:dflash2_draft` | CLI error before engine init |
| DFlash2 GGUF `dflash.attention.causal` missing (a causal=true draft is accepted, section 12); missing `dflash.target_layers`; missing `tokenizer.ggml.mask_token_id` | `weights_dflash.rs` | load error |
| DFlash2 `mask_token_id >= vocab`, `target_layer_ids.len() != 5` or any `>= 64` | `dflash2.rs` | error |
| DFlash2 prompt `>= 64*4096 - width` | `state.rs` | 400-class admission rejection (only when the request would route to DFlash2) |
| DFlash2 on a `Qwen4Moe` target: an EOS mask (`eos_mask_min > 0`), or a sampled or logprobs request on an integrated GPU | `handle_open` in `state.rs`, `request_kind.rs:spec_solo_kind_reason`, `q4m_df2_round.rs:df2_route_reason` | served by AR, no rejection; stderr line `SPEC-ROUTE req=<id> path=dflash2 route=ar reason=<r>` (batched `Qwen4Moe`: `DF2-ROUTE`) |
| DFlash2 pre-flight USM budget | `state.rs` | admission rejection |
| `--dspine-draft` with an MTP head, `--dflash2-draft`, `--dspark-draft`, or a non-dense target | `config.rs:dspine_init_gate` (called at `lib.rs`) | init error starting `DSPINE_REFUSED <mtp\|dflash2\|dspark\|arch>:` |
| `--dspine-width` 2..4 with `--max-ctx + width - 1` past the Tier-0 verify SDP ceiling (`64 * cs_max`; `cs_max` 4096 for 24 q / 4 kv heads at `head_dim` 256, else 2048) | `config.rs:dspine_verify_ctx_gate` (called at `lib.rs`, not by `dspine_init_gate`) | init error `DSPINE_REFUSED ctx-ceiling:`; lower `--max-ctx` or use width >= 5 |
| `--dspine-draft` GGUF not a DSpine file (causal = false is DFlash2; other arch), or `--dflash2-draft` given a DSpine file | `laiath-api.rs:draft_flag_check` over `draft_kind.rs:classify_dflash_draft` | CLI error before engine init |
| DSpine GGUF metadata or tensor set off the pinned layout (arch, causal, window pattern, target layers, mask token, 73-name tensor set, shapes, dtypes) | `weights_dspine.rs:DSpineConfig`, `weights_dspine.rs:validate_dspine_tensors` | load error |
| DFlash2 request exceeding the fast-path attend ceiling mid-generation | `dflash2.rs` | `max_length` capped, stops early with `finish_reason: length`, `tracing::warn!` `dflash2_max_length_capped_at_attend_ceiling` |

Routing (DSpark's own rule is in `dspark-speculative-decoding.md` section 4): DFlash2 routes iff loaded, no video, no grammar, no `engine.disable_mtp`, and a request kind the chosen arm serves (section 4.1); bypass additionally needs `max_concurrent == 1 && !force_scheduler` and a free pool slot (`state.rs`), scheduler needs `max_concurrent > 1 || force_scheduler`; any other request runs on AR (`speculative-request-kind-routing.md`). On an engine started without radix, such a request runs on a private per-request paged cache with radix off. `dflash2_force_scheduler = env LAIATH_DFLASH2_FORCE_SCHEDULER == "1" || (dflash2_radix_active() && !solo_serves_radix) || dropkv_on`, where the solo route serves radix for Qwen4Moe and Qwen3.8-27B targets (`state.rs` `dflash2_radix_forces_scheduler`, `dropkv_gate.rs`).

### 4.1 Request kinds (issue 375)

The paths of this doc serve sampled, logprobs and stop-string requests: DFlash2 on a `Qwen35Dense` or `Qwen4Moe` target, both the solo loop and the scheduler path (including the batched `Qwen4Moe` route), and DSpine (every `--max-concurrent`). The DFlash2 kind rule is `request_kind.rs:spec_solo_kind_reason`; its refusal is a `Qwen4Moe` target with an EOS mask, and on an integrated GPU sampled and logprobs `Qwen4Moe` requests run on AR too.

- **Accept rule**: a sampled request (temperature > 0) builds its posterior with `laiath-sampling` `sampled_accept`, the AR sampler applied row by row to the verify logits with the request's seeded RNG; the draft tokens are point guesses, so accept-if-equal is exact. The accept length and the bonus token come from that run; the longest-prefix accept, stop cut, length clamp and KV/GDN commit are unchanged. The first token is drawn the same way from the prefill row. A greedy request without logprobs runs the argmax path. On the scheduler path each session draws from its own rows of the shared verify call (`spec_decode/verify_rows.rs:sampled_round`).
- **Logprobs**: taken from the sampled run, or for a greedy request from the verify rows (`spec_decode/verify_rows.rs` on the device, host rows on `Qwen4Moe`), and emitted through the AR logprob emitter.
- **Stop strings**: the API matches the string and cancels the request; the loop reads the cancel flag once per round, releases the session and finishes `cancelled`. Stop tokens and `max_tokens` are still cut inside the accepted run.
- **Line**: each served request prints one `SPEC-DONE req=<id> path=<dflash2|dspine> finish=<stop|length|cancelled> tokens=<n> drafted=<d> accepted=<a>` (`request_kind.rs:spec_done_line`); a request served by the DFlash2 scheduler path appends ` batch=<b>`, the most sessions of any verify call that included it (`spec_done_line_batch`). The full table per path is in `speculative-request-kind-routing.md`.

## 5. Lifecycle and memory

- Draft weights: loaded once at engine init (`lib.rs`; DSpark's load and quantisation: its own doc); DFlash2 projections are loaded by tensor dtype: BF16-resident for the original BF16 drafter, Q4_K/Q6_K SOA-resident for a K-quant file (Q6_K for `attn_v`/`ffn_down` on layers 2 and 4), conv projections and selector hidden projection dequantised to BF16, the two selector codebooks to HOST f32 `[vocab, selector_rank]` (`weights_dflash.rs`).
- DFlash2 `target_layer_ids` = GGUF `dflash.target_layers` minus 1 (`weights_dflash.rs`); DFlash1 uses `dflash_config.target_layer_ids` from `config.json` or falls back to `build_target_layer_ids(num_target_layers, n_hidden_layers)` (`weights_dflash.rs`; unit test `target_layer_ids_qwen3_8b`).
- `DFlashScratchPool` (`dflash.rs (draft)`): one `DFlashCtxCache` per admittable session (`max_concurrent`) plus a shared `DFlashRoundScratch` sized for `dflash2_round_slots = min(cobatch_width, max_concurrent)` slots (`lib.rs`). DSpark has one engine-global pair instead, which is why it is single-session (its own doc, section 5).
- DFlash2 per-request `thc_gpu`, `DFlash2SlotState` and pool slot are released on every terminal path (bypass wrapper `state.rs`; scheduler via finalize).
- DSpark / DFlash2 (with the radix switch resolved off: `--no-dflash2-radix`, a target other than Qwen4Moe and Qwen3.8-27B without `--dflash2-radix`, a Qwen3.8-27B target whose fit check fails, or a Qwen4Moe target on the PTL iGPU at any `--max-concurrent`, where radix resolves off: no `q4m_df2` on the iGPU at mc > 1, no solo radix route at mc 1) skip the engine-wide `shared_fa_kv_backing` and `gdn_state_pool` allocation (`lib.rs`), and every request on such an engine has radix disabled (`state.rs`).

## 6. Interactions

| Other feature | Behaviour | Evidence |
|---|---|---|
| MTP (Qwen / Gemma 4) | mutually exclusive with DSpark and DFlash2 at init | `lib.rs` |
| Continuous batching | DSpark: none (single session). DFlash2: N-session draft + verify co-batching | section 3.4; `continuous-batching.md` |
| Radix prefix cache | DSpark: always off. DFlash2: default on for a Qwen4Moe target on a discrete GPU (ragged engine `q4m_df2` at mc > 1; at mc 1 the mc 1 solo route serves radix itself), default on for a Qwen3.8-27B (`qwen35`) target at any `--max-concurrent` when it fits device memory (else off; see the fit check in section 12) (scheduler slots serve radix, discrete GPU and PTL iGPU), and off for other targets unless `--dflash2-radix`; `--no-dflash2-radix` / `LAIATH_DFLASH2_RADIX=0` is off everywhere; `=1` on a Qwen4Moe target on the PTL iGPU at mc 1 resolves off (no radix route there). Resolved once at engine init by `dflash2_radix_decide` and latched via `OnceLock` (`lib.rs`, `latch_dflash2_radix`), and the request must get a scheduler slot (or, for a Qwen4Moe target at mc 1, the solo route); the radix hit is only safe because of thc-provenance replay (R13 comment, `state.rs`) | `state.rs` |
| DropKV | DFlash2 only (scheduler path; DropKV forces N=1 onto the scheduler path); round runs at prefill end and at a `ReadyToDraft` boundary (`dropkv_dflash2_round`, `state.rs`, gate `dropkv_gate.rs`); see `dropkv-kv-eviction.md` | `state.rs` |
| Vision | DFlash2 supports images (M-RoPE table placed on the bypass `Session`, per-chunk ViT splice); the draft itself uses flat 1-D RoPE positions, accept rate on image prompts unmeasured | `state.rs`; DSpark routes images to AR (`config.rs`) |
| Grammar | not combined; request runs on AR | `state.rs` |
| Thinking / tool parsing | the bypasses emit raw decoded token text as `Content` events | `state.rs` |

## 7. Config surface

| Knob | Default | Read at |
|---|---|---|
| `LAIATH_DSPARK_GQA_NATIVE` | on; `0` disables the `head_dim == 256` native attention in the shared draft network (also used by DSpark) | `dflash.rs (draft)` |
| `--dflash2-draft <gguf>` / `--no-dflash2` | unset | `laiath-api.rs:dflash2_draft |
| `--dspine-draft <gguf>` / `--no-dspine` | unset; `--no-dspine` wins over `--dspine-draft`; needs `--no-mtp` on a target with an embedded NextN block | `laiath-api.rs:dspine_draft`, `laiath-api.rs:no_dspine`, `laiath-api.rs:draft_flag_check` |
| `--dflash2-cobatch-width W` -> `LAIATH_DFLASH2_COBATCH_WIDTH` | `min(max_concurrent, 4)`; explicit `> 8` refused | `laiath-api.rs:dflash2_cobatch_width`; `lib.rs` |
| `--dflash2-radix` -> `LAIATH_DFLASH2_RADIX=1`; `--no-dflash2-radix` -> `=0` | unset: on for Qwen4Moe on a discrete GPU (ragged engine at mc > 1, solo route at mc 1) and for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit check in section 12) (`dflash2_qwen35_default_route`; at mc 1 the N=1 bypass serves radix itself), off otherwise. The Qwen3.8-27B DFlash2 CI profiles without the flag serve radix and allocate the pools only when the fit check passes on the card (otherwise radix stays off); the radix-specific profiles already pass `--dflash2-radix` | `laiath-api.rs:dflash2_radix`, `no_dflash2_radix`; `lib.rs:dflash2_radix_decide` |
| `LAIATH_DFLASH2_FORCE_SCHEDULER=1` | off | `state.rs`; `dropkv_gate.rs` |
| `LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB`, `LAIATH_SAFE_USM_MB` | 2048 MB; 0.95 x device memory | `state.rs` |
| `LAIATH_PREFILL_CHUNK_SIZE` | per-arch default; sets the ctx-ingest slab (`chunk_t`) | `lib.rs` |
| `LAIATH_DFLASH2_HOST_TOPK`, `LAIATH_DFLASH2_HOST_CONV`, `LAIATH_DFLASH2_VERBOSE` | off (host oracles / per-round log) | `dflash2.rs`; `dflash.rs (draft)` |
| `LAIATH_DFLASH2_TRACE_HASH`, `LAIATH_DFLASH2_SNAP`, `LAIATH_DFLASH_DEBUG` | off (diagnostics; extra D2H and syncs) | `dflash2.rs` |

There is no `--dflash2-block-size` (block size comes from the GGUF) and no CLI/ABI switch for DFlash1. ABI field: `dflash2_draft_path` (`laiath-engine-abi/src/lib.rs`); DSpark's is in its own doc.

## 8. Observability

On a `Qwen4Moe` target the route of each request (`spec`, `ar` or `df2_batch`) and its reason (`ok`, `images`, `grammar`, `pool_full`, ...) is also returned to the client as the optional `usage.route` and `usage.route_reason` fields of `/v1/chat/completions` (non-streaming response and final streaming usage chunk); they are omitted for every other model.

- `RFeatureTrace` (surfaced as `laiath_metrics.features` by `laiath-api/src/engine.rs`; DSpark's fields are in its own doc): DFlash2 bypass sets `m5_cycles = rounds`, `m5_mtp_drafted = rounds * (width - 1)`, `m5_mtp_accepted = sum(acceptance_lengths) - rounds` (`state.rs`). `mean_accept_len = (m5_mtp_accepted + m5_cycles) / m5_cycles`. UNVERIFIED: the m5 fields the scheduler path fills for DFlash2 (`m5_cycles`, `m5_verify_ms_total`, `m5_draft_ms_total` are incremented in `step_dflash2_*`; drafted/accepted counters were not traced).
- stderr markers (`eprintln!`, no tracing across the cdylib boundary): DFlash1 `[dflash] prefill:`, `first_token=`, `round N: accept=a/b`, `done:` (`dflash.rs (driver)`); loaders `[dflash] config:`, `using ... target_layer_ids`, `loaded gguf layer`, `gguf load complete` (`weights_dflash.rs`); DFlash2 `[dflash2] gguf config:`, `target_layer_ids: raw_gguf=`, `start:`, `done:`, `request done:`, `[dflash2.pool] acquire slot=` (`weights_dflash.rs`, `dflash2.rs`, `state.rs`); per-round `[dflash2] round` only with `LAIATH_DFLASH2_VERBOSE=1` (`dflash2.rs`).
- tracing events: `dflash2_draft_loaded` (`lib.rs`), `dflash2_dspark_pool_skip` (`lib.rs`), `dflash2_sched_seeded` (`state.rs`), `admission_rejected_dflash2_attend_ceiling` (`state.rs`), `dflash2_max_length_capped_at_attend_ceiling` (`dflash2.rs`). Which of these reach a log sink from inside the engine cdylib is UNVERIFIED.
- DSpine: stderr marker `DSPINE_LOADED layers=.. block=.. window=.. taps=.. mask=..` at engine init (`lib.rs`); tracing event `DSPINE_ROUTE req=<id> route=<spec|ar> reason=<greedy|sampled|alloc_failed|grammar|disable_mtp|slot_busy|video_unverified>` once per request (`state.rs`, `dspine_route` in `config.rs`); stderr line `SPEC-DONE ... path=dspine` for a served request (section 4.1); init refusals start `DSPINE_REFUSED <mtp|dflash2|dspark|arch|turboquant|ctx-ceiling>:` (`config.rs:dspine_init_gate`; `ctx-ceiling` comes from `config.rs:dspine_verify_ctx_gate`, called from `lib.rs`).
- No `/v1/metrics` counters specific to DFlash/DSpark exist (`laiath-api` source mentions neither name outside `laiath-api.rs` flags).

## 9. Limits

- No rejection sampling against draft probabilities: acceptance compares token ids. A greedy request accepts by argmax and a sampled one by the AR sampler, on the solo and scheduler paths alike (section 4.1).
- DFlash2 bypass (`max_concurrent == 1`): tokens stream and cancel is read once per round, so a cancel or stop-string match takes effect within one round. Scheduler path streams per round and honours cancel per tick.
- DFlash2 batched forward only for the `(32, 8, 128)` draft shape and `q_len` 1..8; co-batch width explicit cap 8, smart default cap 4 (the comment at `lib.rs` records that N=5 trips a missing chunk loop in the batched draft LM head and N=6-8 are memory-infeasible on a 28.5 GB device).
- DFlash2 uses a union-slice sliding-window approximation once `ctx_len + q_len > sliding_window` and prints a one-time warning (`dflash.rs (draft)`).
- Multi-slab ctx ingest is not bit-exact versus a single slab (kernel-arm flip below M = 64 mitigated by tail rebalance); acceptance is an accept-rate property only because verification is exact (`dflash.rs (draft)`).
- DFlash1 driver: host thc, full re-upload and ctx-cache recompute every round, host argmax over `[B-1, vocab]` logits, single prompt per call.
- DSpine: the draft is loaded as a pinned-geometry GGUF (5 layers, 73 tensors); any other geometry is a load error. Grammar, `engine.disable_mtp`, video and busy-slot requests run on AR (section 3.5.1).
- Measured throughput / accept-length numbers are NOT recorded here. Perf profiles that exercise these paths live in `workloads/ci-profiles/Q4_K_M-QWEN38-27B-DFLASH2*.json` (DSpark's profile is in its own doc); their `_comment` fields contain numbers whose commit and date are not stated, so they are not repeated.

## 10. Tests (all verified to exist)

Rust, GPU / model-gated (most return early when the env var or fixture is missing, so a green run without them is not evidence):
- `laiath-core/tests/e2e_dflash_test.rs` (DFlash1 vs PyTorch `spec_generate`, `block_size = 4`, `max_new_tokens = 16`, 3 prompts; needs `QWEN3_8B_PATH`, `QWEN3_8B_DFLASH_PATH` and fixtures in `laiath/reference_data_dflash/`, a directory that does not exist in this checkout, so the test skips here), `dflash_forward_test.rs`, `dflash_weights_load_test.rs` (`QWEN3_8B_DFLASH_PATH`), `dflash_gguf_load_test.rs`, `dflash2_gguf_load_test.rs`, `dflash2_geometry_smoke_test.rs`, `dflash2_generate_smoke_test.rs` (`DFLASH2_TARGET_GGUF`, `DFLASH2_DRAFT_GGUF`), `dflash2_draft_batched_equiv_test.rs` (N = 2, 3, 4 vs sequential).
- `laiath-engine-base/tests/qwen_verify_parity.rs` (uses `LAIATH_TEST_DFLASH2_GGUF`).
- Kernels: `laiath-kernels/tests/gpu_attention_noncausal_test.rs`, `gpu_rope_asymmetric_test.rs`, `gpu_gqa_nc_native_parity_test.rs`, `dflash2_gqa_noncausal_nsess_parity_test.rs`, `gpu_dflash2_grouped_dyn_conv_test.rs`, `dflash2_largem_proj_arm_equiv.rs`.
- No-GPU unit tests (DSpark's are in its own doc): `weights_dflash.rs` `target_layer_ids_*`, `resolve_rope_dim_table`; `state.rs` `dflash2_*cap*` tests; `dropkv_gate.rs` `dflash2_force_scheduler_table`; `config.rs` `dflash2_sampling_refused_table`.
- DSpine S1 no-GPU unit tests (section 3.5): `weights_dspine.rs` `config_table`, `tensor_table`, `parsed_fields`; `draft_kind.rs` `classify_table`; `config.rs` `dspine_gate_table`, `dspine_route_table`; `laiath-api.rs` `draft_flag_table`. The registry row lists them as `path::test_name` (`feature-registry.yaml`, `dflash-speculative-decoding`).

Python e2e (`workloads/tests_e2e/`): `test_perf_sweep.py` (`test_dflash2_accept_guard_qwen38`, `test_perf_sweep_qwen38_dflash2`, `test_perf_sweep_qwen38_dflash2_cb4_radix`).

Related docs: `docs/features/dspark-speculative-decoding.md`, `docs/features/continuous-batching.md`, `docs/features/dropkv-kv-eviction.md`, `docs/features/mtp-speculative-decoding.md`.

## 11. Regression guards

Covers DFlash2 solo (`max_concurrent 1`) and DFlash2 batch (N-session). DSpark's guards are in `dspark-speculative-decoding.md`. Guards are `cargo test` ULTs (design: `docs/harness/feature-regression-guard-design.md` section 9), each tagged `feature="dflash2` / `dflash2-batch"` in its `#[laiath_test]` attribute (marker enum: `workloads/test_markers.yaml`). Tiers: L = CPU only, default features; G = needs the SYCL build and a GPU, no model weights; E = GPU + model.

**G/E run recipe** (from `laiath/`): put the oneAPI `bin` dirs on `PATH` (`/c/Program Files (x86)/Intel/oneAPI/2026.1/bin`, `.../compiler/2026.1/bin`, `.../ocloc/2026.1/bin`), `export LAIATH_TEST_GPU=1`, add `--offline --features sycl`, and end the test arguments with `--test-threads=1`. The tests share one device: in parallel they fail with `get_queue() called with null active queue`, `AllocFailed` or `USM alloc failed`, and without `LAIATH_TEST_GPU=1` several of them print SKIP and return green. Run column = result on 2026-10-27 on an Arc 140V (integrated UMA) box at `55ebe6c05`; the dGPU branches could not run here.

| ID | Invariant | Guard (run from `laiath/`) | Tier | Run |
|---|---|---|---|---|
| DF-I1 | target layer ids and RoPE dim resolution (shared with DSpark) | `cargo test -p laiath-engine-base --lib -- target_layer_ids resolve_rope_dim` | L | 4 passed |
| DF-I2 | radix snapshot-position cap rules for DFlash2 (5 `state.rs` tests), the FA decode attend-ceiling cap, and 3 `dropkv_gate.rs` tests (`dflash2_force_scheduler`, DFlash2 round boundary and cadence) | `cargo test -p laiath-engine --lib dflash2_` | L | 9 passed |
| DF-I3 | draft kernels (solo): grouped dynamic conv (4), large-M projection arm (2), non-causal attention (3), asymmetric RoPE (4), native GQA (2) | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test gpu_dflash2_grouped_dyn_conv_test --test dflash2_largem_proj_arm_equiv --test gpu_attention_noncausal_test --test gpu_rope_asymmetric_test --test gpu_gqa_nc_native_parity_test -- --test-threads=1 --nocapture` | G | all passed, but `gpu_attention_noncausal_test` and `gpu_rope_asymmetric_test` each print `SKIP: ... fixtures missing` for their PyTorch-fixture case (`laiath/reference_data_dflash/` does not exist in this checkout), so those cases did not run |
| DF-I4 | GGUF load, geometry smoke, generate smoke | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-core --test dflash2_gguf_load_test --test dflash2_geometry_smoke_test --test dflash2_generate_smoke_test -- --test-threads=1 --nocapture` | E | 2 + 2 + 2 passed (52 s for the generate smoke), no skip line in the output |
| DB-I1 | batched N-session non-causal GQA kernel matches the per-session reference | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test dflash2_gqa_noncausal_nsess_parity_test -- --test-threads=1` | G | 4 passed |
| DB-I2 | batched draft equals sequential draft for N = 2, 3, 4 | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-core --test dflash2_draft_batched_equiv_test -- --test-threads=1` | E | 4 passed (about 2.5 min; 3 of 4 fail without `--test-threads=1`) |
| DB-I3 (new) | co-batch width rule: default `min(max_concurrent, 4)` and at least 1, an explicit width wins, hard cap 8 above the default cap (11-row table) | `cargo test -p laiath-engine-base --lib dflash2_cobatch_width_rule_table` | L | 1 passed; fails when the default cap is raised (checked by mutation). The rule was extracted from the engine init into `dflash2_cobatch_width` (`lib.rs`), behaviour unchanged |
| DF-I5 (new) | temperature predicate `config.rs` `dflash2_sampling_refused` (no route calls it since issue 375): `temperature <= 0` (incl. omitted -> 0.0, -0.0) admitted, any positive value (incl. `f32::MIN_POSITIVE`, 1e-6, 1.0) and NaN sampled | `cargo test -p laiath-engine-base --lib dflash2_sampling_refused_table` | L | not yet run (queued). The predicate only; the DFlash2 request-kind gate has its own table, `request_kind.rs` `dflash2_kind_reason_table` |

**Run before you push, if you touch:** `dflash2.rs`, `weights_dflash.rs`: DF-I1, DF-I2. `dflash.rs (draft)` (shared with DSpark): DF-I3, DB-I1 and the DSpark guards. The N-session verify or co-batch width (`state.rs` scheduler `step_dflash2_*`, `verify.rs` batched path, the width rule in `lib.rs`): DB-I2, DB-I3 and the continuous-batching guards. `dropkv_gate.rs` (`dflash2_force_scheduler`): DF-I2 and the DropKV guards.

**Shared code hot spots:** `state.rs`, `lib.rs`, `dropkv_gate.rs`, `verify.rs`, `dflash.rs (draft)`.

**Known unguarded:**
- The request-kind gates (section 4.1) are pinned by `request_kind.rs` `spec_solo_kind_reason_table` (served kinds) and `dflash2_kind_reason_table` (the integrated-GPU `Qwen4Moe` fallback), and the sampled accept by the `laiath-sampling` `spec_accept_tests`, but the `handle_open` call site is sycl-only and no `cargo test` covers it.
- The two PyTorch-fixture cases in DF-I3 never run in this checkout, so asymmetric RoPE and non-causal attention are checked only by their synthetic cases here.
- `qwen_verify_parity.rs` (uses `LAIATH_TEST_DFLASH2_GGUF`) is a verify-path guard that this edit did not tag; `cb_batch_n_m_draft_paged_equiv_test.rs` (the batched draft + paged equivalence) does not compile with `--features sycl` at this commit (5 `E0061`/`E0308` errors from `mtp_prefill_soa` and neighbours having changed signature), so the batched-draft paged path has no running equivalence guard; the DFlash1 driver tests (`e2e_dflash_test.rs`) skip because the fixtures are missing (section 10).

## 12. Qwen4-35B-A3B (arch `qwen4moe`) target

DFlash2 serves Qwen4-35B-A3B (`Qwen4Moe`) through `--dflash2-draft <draft.gguf>`.

- **Drafter file**: the BF16 file `dflash2-Qwen4-35B-A3B-BF16.gguf` is the primary and required DFlash2 drafter for this target; its projections load BF16-resident.
- **Launch**: `--no-mtp` is required (MTP and DFlash2 are mutually exclusive at init). `--max-concurrent 1` selects the solo route; `--max-concurrent N` up to 4 selects the batched route (section 12.1).
- **Routing**: greedy, sampled, logprobs and stop-string requests go through DFlash2 on the solo route (section 4.1, issue 375); grammar requests are served by AR.
- **Capture knob `LAIATH_DFLASH2_CAPTURE`**: `hcin` (default, see `laiath/crates/laiath-diag/env-registry.md`), `mean` or `s0`; an invalid value is an error at server start. `hcin` gave the best acceptance in the A/B comparison.
- **`accept_len_mean`**: the mean over rounds of accepted drafts + 1 (the bonus token), printed as `DF2-ACCEPT-HIST n_rounds=<n> accept_len_mean=<f> per_pos=<p0..p6>`; a null drafter would give 1.0.
- **Lossless means the near-tie rule**: the base qwen4moe prefill is not run-to-run deterministic above 64 prompt tokens (see `docs/models/qwen4-35b-a3b/qwen4-35b-a3b.requirements.md`), so DFlash2 output can differ from a single AR run at near-ties, and streamed and non-streamed text of long prompts can differ for the same reason.
- **No DFlash v1 drafter** exists for this target.
- **Tests**: `laiath-core/tests/df2_q4m_capture_verify_test.rs` (capture per value), `df2_q4m_verify_test.rs` (verify m=8, exact and route legs).
- Performance figures for this target are not recorded in this doc; measure with the perf profiles under `workloads/ci-profiles/`.

### 12.1 Batched DFlash2, ragged row-table verify

Up to 4 sessions share one DFlash2 verify forward per round.

Optimization checklist for this path (verify rows, width policy, drafter body / head / top-k, host pipeline between draft and verify, drafter part of TTFT, hang safety): `skills/pipeline/references/mandatory-items-spec-decode.md` (SD-1..SD-7), with the round-2 lessons in `skills/pipeline/references/optimization-lessons-qwen4.md`.

- **Launch**: `--no-mtp --max-concurrent 4 --dflash2-draft <draft.gguf>`.
- **Route**: a ragged row-table verify packs the rows of all active sessions into one target forward (at most 32 rows per round). Each session keeps its own width.
- **Output identity**: greedy output is token-identical to solo DFlash2 and to batched AR (up to the near-tie rule above).
- **Shared KV**: batched slots share one paged KV pool; the solo and AR arms use a smaller pool.
- **`--max-concurrent` > 1**: a Qwen4Moe `--dflash2-draft` start builds the batched DFlash2 engine on a discrete GPU and on a PTL iGPU alike (the iGPU verify runs the m-row kernels), so concurrent requests take `DF2-ROUTE route=df2_batch`. Only a build without the `sycl` feature refuses this configuration at startup (`LAIATH_DF2_STRICT_ROUTE` is still parsed and an invalid value is an error). A `Qwen35Moe` (Qwen3.6) target always refuses.
- **Fallback routes** (feature fallback only, never a speed demotion): grammar, `engine.disable_mtp`, image and EOS-mask requests are served by batched AR and log `DF2-ROUTE route=ar reason=...`.
- **Solo bypass logs no `DF2-ROUTE`**: with `--max-concurrent 1` the batched route state is out of scope (`q4m_df2_round.rs` `Admit::finish` returns early), so no `DF2-ROUTE` line is printed; the route of a request is read from the `[route] req_id=... route=ar reason=...` line and the `video_route_ar` event instead.
- **Round end**: EOS, stop-token and `max_tokens` cut the output after accept.
- **Request kinds** (issue 375): the batched route serves sampled, logprobs and stop-string requests (section 4.1). It uses the `want_logits` flag of the verify step, reads the rows of a sampled or logprobs session to the host, and for a sampled session feeds the drawn tokens to the accept step `dflash2_q4m_accept` as its posterior; a served request prints `SPEC-DONE ... batch=<b>`.

#### Radix (default on)

DFlash2 radix prefix reuse is on by default for a Qwen4Moe target on a discrete GPU: with the ragged engine `q4m_df2` at `--max-concurrent > 1`, and at `--max-concurrent 1` the mc 1 solo route serves radix itself (the solo bypass `run_dflash2_speculative_qwen_inner`, never `q4m_df2`): its own prefix match capped at `prompt_len - 2047` (about 6.4K-token prompts need a 4096 rung), `seed_radix_replay_base` plus replay ingest of `prompt[snap..]` through the thc tap (R13), chunk-end GDN rungs, a prompt-key publish at request end, and echo lines `[dflash2_solo] radix route=<hit|cold> ...` / `[dflash2_solo] radix publish ...`. A Qwen3.8-27B target defaults on the same way at any `--max-concurrent` when it fits device memory (else off; see the fit check below) through the N=1 bypass itself at `--max-concurrent 1` (as the Qwen4Moe solo route; image requests stay cold) and through its scheduler slots above 1 (about 4-6.5 GB for the shared KV backing and GDN pool). Opt out with `--no-dflash2-radix` or `LAIATH_DFLASH2_RADIX=0` (the solo route then runs today's path unchanged). `LAIATH_DFLASH2_RADIX=1` on the PTL iGPU at mc 1 resolves off. Engine init prints exactly one boot line, `[dflash2] radix on=<0|1> source=<default|env> default_on=<0|1> served=<0|1>`. When on, the shared FA KV backing and the GDN state pool are allocated at init; the route's private `q4m_df2_kv` pool is then not allocated (`q4m_df2_kv_needed`: only without a shared backing), so radix on costs about +1.06 GB (the GDN pool) and no extra FA KV (B70, `--max-concurrent 4`, `--max-ctx 8192`).

Qwen3.8-27B fit check: with `LAIATH_DFLASH2_RADIX` unset, the Qwen3.8-27B default (any `--max-concurrent`) turns radix on only when the device bytes live at engine init plus the shared KV pool (`pool_blocks` x block bytes), the GDN snapshot pool, the worst-case GDN per-token verify scratch (`dflash2_round_slots` x draft block size rows, the same formula `GdnPertokPool::ensure_cap` refuses with) and the request headroom `LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB` (default 2048) fit the safe device budget (`LAIATH_SAFE_USM_MB`, default 0.95 x device memory); otherwise radix resolves off. The engine prints `[dflash2] radix fit=<0|1> need_mb=... budget_mb=...` before the `[dflash2] radix on=` line. On the 26 GB Arc B390 iGPU at `--max-concurrent 2 --max-ctx 8192` (776 KV blocks, 16 GDN snapshot slots) the check resolves off: with radix on there, every DFlash2 verify was refused by `ensure_cap`. `--dflash2-radix` skips the check, so on such a box it still fails at verify; `LAIATH_POOL_CUSHION` and `LAIATH_GDN_SNAPSHOT_SLOTS` shrink the pools. At `--max-concurrent 1` the per-token term counts one slot; on the Arc B390 at `--max-ctx 8192` (264 KV blocks, 16 GDN snapshot slots) the check is expected to pass with about 0.5 GB to spare, and a loaded `--mmproj` vision tower can tip it off (`LAIATH_GDN_SNAPSHOT_SLOTS=8` frees about 1.2 GB).

Limit (existing design, not a defect): a DFlash2 radix hit resumes from a GDN snapshot taken at a prefill chunk end (chunk 4096 at `--max-concurrent 4`), and the resume point is capped at `prompt_len - 2047` because the draft's sliding window is 2048 (`state.rs` `draft_reuse_window`). A prompt of about 6143 tokens or fewer therefore never hits on this route at the default chunk size, with radix on or off; the 4096-token rung is reused by longer prompts (measured: a 6448-token prompt sent twice, `matched=4096` on the second send, output equal to the cold run). R01-R03 use ~6.4K-token prompts for that reason.

#### Radix reuse below the draft window

For other targets the radix reuse boundary is capped at `prompt_len - (window - 1)`, so a prompt shorter than the draft window never reuses. The cap keeps the replay base inside the kernel window bound (rows below the base have no thc source); the draft has no GDN state. A Qwen4Moe target with a causal drafter lifts the cap: `dflash2_short_prompt_floor(arch, drafter_is_causal)` in `state.rs` is true only for that pair, and the three cap sites (solo route, scheduler admission, follower relookup) and the two DFlash2 seed sites all use it.

When it holds, the draft ctx is seeded with `seed_radix_replay_floor(base)`, which pins `win_floor = base` (every other seed clears it). The host then translates the three window scalars the kernel reads (`ctx_len`, `win_start`, `cache_base`) by subtracting the floor, which keeps the output because the kernel uses them only as differences and RoPE is applied on the host (`dflash_win_scalars`). A non-causal drafter with a non-zero floor is refused, since only the causal arms translate. A forward that finds an empty ctx while a floor is set, or a floor that collapses the window, returns an error instead of resetting. With `LAIATH_DFLASH2_VERBOSE=1` the `[dflash2] round` lines print `win_start=<effective start> floor=<win_floor>`; `floor=0` means no floored seed.

## 13. Qwen4-35B-A3B DFlash2 solo on an integrated GPU

DFlash2 solo also runs on an Intel integrated GPU (Xe3, 32 GiB memory budget, n-gram PLE table on SSD).

- **Served config**: `--dflash2-draft <drafter.gguf> --no-mtp --max-concurrent 1`, `LAIATH_MEM_BUDGET_GIB=32`, PLE source SSD (`auto` on the integrated GPU). Verify width M=8 (`block_size=8 width=8 drafts=7`).
- **Routing**: greedy, sampled, logprobs and stop-string requests go DFlash2 on this solo route (section 4.1, issue 375). DFlash2 start-up refuses when the Qwen4Moe MTP head is loaded.
- **Verify rows**: rows m=2..8 are bit-identical to the AR decode step. On the integrated GPU, rows above the attention m-row cap of 5 run the AR decode step per row, and GDN at m=8 takes the per-row path.
- **Kernel rule**: the integrated GPU keeps its own kernels where the discrete-GPU kernels are sized for a larger device; the discrete-GPU code paths are unchanged and use the `dgpu_*` copies selected by `laiath_gpu_is_integrated()`.
- **Known limit**: the 8-row verify cost (per-row GDN, per-row AR attention above m=5) outweighs the acceptance gain on this device.

## 14. Muse-Glimmer 1.5 30B (arch `MuseGlimmer`) DFlash2 solo spec

Model facts: `docs/models/muse-glimmer/muse-glimmer.requirements.md`. Solo only; batched spec is a later stage. Numbers below are design values; no measured result is quoted here.

### 14.1 Admission

- The solo DFlash2 init arm admits `ModelArch::MuseGlimmer`. For this arch the drafter `block_size` may be 2..16 (the draft runs the full block, q_len 16) and the verify width is `LAIATH_DFLASH2_VERIFY_WIDTH` in 2..`block_size`, default 3 (`DF2_VERIFY_WIDTH_DEFAULT`; tunable).
- Tap layers follow the loader rule (GGUF ids minus one). The diagnostics-only `LAIATH_DFLASH2_TAP_RAW=1` uses the GGUF ids unchanged (negative control only).
- The 400 sampling refusal exempts this arch as it exempts Qwen4Moe.

### 14.2 Verify (m-row, row invariance)

- `verify_muse_glimmer` (`forward/muse_glimmer/verify.rs`) runs all 52 layers on m rows at positions `[pos, pos+m)` through muse-only verify entries, never the prefill GEMM (its rows depend on m). Row r of the result depends only on row r's input, not on m or the other rows, and is the same run to run.
- Kernel facts: the IQ3_XXS ops (Q+gate pair, attn_out, FFN gate+up, down) are bit-equal to the m=1 decode entries for every m 1..16; Q8_0 K/V reuse the existing m-row entry (bit-equal across m); the Q4_K lm_head entry matches AR within 1e-5 of the largest AR value per vector; the attention entry is bit-equal to the decode entry for attend lengths below 8192 and within a small relative bound of the AR fallback outside it. AR decode numerics are unchanged.
- Tap capture: prefill and verify capture the tap layers' rows into the drafter's context through the shared capture target; the AR path captures nothing.
- Round: accept by the longest matching prefix plus bonus token; rollback sets `session.pos = pos_start + keep` (full-length paged KV, rows past pos are rewritten before any read). The per-row EOS mask follows the AR rule at the same generated index. The draft head is the raw lm_head output: the muse logit scale and final softcap are not applied before the top-k and the selector (scaling the selector unary over-weights the codebook term and lowered the accept length; the z-lab reference and llama.cpp both feed raw logits).
- A declined verify kernel returns a typed error (no kernel fallback inside verify, which would break row invariance). The request is not failed: the round commits nothing and the request continues on plain AR from `session.pos`.

### 14.3 Routes and reasons

One `MG-SPEC-ROUTE` line per request when the drafter is loaded. Spec requires: greedy (`temperature <= 0` or `top_k == 1`), no grammar, no images, no logprobs, no force-scheduler input, `max_concurrent` 1 with no other active request. Reasons for AR, checked in order: `disable_mtp`, `grammar`, `images`, `sampling`, `logprobs`, `scheduler` (priority scheduling, DropKV, env `LAIATH_DFLASH2_FORCE_SCHEDULER=1`, radix), `concurrent`, `pool_full`. Stop strings stay on the spec route; the API layer cuts them for every route.

### 14.4 Streaming

Tokens reach the client per round (accepted tokens plus bonus, clamped at the stop id and `max_tokens`), then the tail is flushed; nothing after a stop id is emitted. `finish_reason` is stop when the last committed token is eos-like, else length. `usage.completion_tokens` equals the AR count. A mid-request decline continues on AR with the same emit state.

### 14.5 Log lines

- `MG-SPEC-INIT block=<b> verify_width=<w> taps=[..] mask=<id>` once at load.
- `MG-SPEC-ROUTE req=<id> route=<spec|ar> reason=<ok|...> active=<n>` per request.
- With `LAIATH_DFLASH2_VERBOSE=1`: `MG-SPEC round=<n> vw=<w> accept=<a> pos=<p> start=<s> ctx_end=<e>` after each rollback.
- `MG-SPEC-STOP req=<id> row=<r> vw=<w> kind=<draft|bonus>` when a stop id is in the committed run.
- `MG-SPEC-DECLINED req=<id> op=<op> m=<m> rc=<rc> pos=<p> route=ar` once when a verify declined.
- `MG-SPEC-DONE req=<id> rounds=<n> mean_accept_len=<x> tokens=<n> finish=<stop|length> declined=<0|1>`; parsers read fields by name.
- With `LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE=1`: `MG-SPEC-ADAPT m_hist=<counts for widths 2..8> explore=<n> cur=<w> ms=<per-width ms> conf_rate=<12 bin rates> conf_past4=<share> chosen_wide=<n>` once per request; `conf_past4` is the share of drafter rounds whose position-4 chain confidence falls in a bin with an accept rate of 0.5 or more, and `chosen_wide` counts the rounds where the policy's own pick (not an explore round) verified width 5 or more.

### 14.6 Adaptive verify width (opt-in)

`LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE` (off by default) lets a muse-glimmer request move its verify width within 2..8 between rounds instead of keeping the fixed `LAIATH_DFLASH2_VERIFY_WIDTH`. Each drafter round drafts at the widest width (8). The drafter's chain confidence prices each extra position through an engine-wide accept rate per confidence bin (seeded, then learned from verified positions), and the per-width round cost (seeded from fixed-width runs, then learned) prices each width; the width with the most expected tokens per millisecond is verified, ties going to the narrower. Every Nth drafter round verifies the widest width instead (`LAIATH_MUSE_GLIMMER_SPEC_EXPLORE`, default 32, 0 = off, a non-integer value is refused at server start). There is no lookup. The default stays off, and only the number of verified positions changes: verification decides every token. Each request prints one `MG-SPEC-ADAPT` line (see 14.5).

Full-domain proof: verify row r is bit-identical across widths 2..8 and run to run, at short start positions (64) and long ones past the 2048 sliding window (4100, 8000), so every greedy accept decision and token equals the fixed-width route with no near-tie exception; the device argmax of each width equals the host argmax of its rows. The device test `muse_verify_width_invariant_adaptive_range` (`laiath/crates/laiath-engine-base/tests/muse_glimmer_verify_parity.rs`) prints `MG-ADAPT-WIDTHS widths=2..8 starts=64,64,4100,8000 rows=140 equal=true r2r=true argmax=true` only when all 140 compared rows match.

The arm is judged on raw decode tokens per second, not on the roofline ratio.
