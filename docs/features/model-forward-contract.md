---
feature_id: model-forward-contract
feature_name: Model Forward Contract (what each forward is and who owns what)
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: Model Forward Contract

Audience: a developer enabling a NEW model architecture. Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
Short names: `state.rs` = `laiath-engine/src/state.rs` (scheduler driver); `lib.rs` = `laiath-engine-base/src/lib.rs` (engine init);
`M/` = `laiath-engine-base/src/model/`; `qwen/` = `M/forward/qwen/`; `gemma4/` = `M/forward/gemma4/`; `session_cache.rs` = `M/session_cache.rs`;
`config.rs` = `M/config.rs`; `weights.rs` = `M/weights.rs`.
Scheduler mechanics (budget, tick order, admission) are in `docs/features/scheduler.md`. Batched decode/verify kernel structure is in `continuous-batching.md`; draft-head and verify protocol details are in `mtp-speculative-decoding.md`, `gemma4-mtp-speculative-decoding.md`, `dflash-speculative-decoding.md`.

## 1. Summary

- There is NO trait or registry that a new arch implements. The arch traits in `M/arches.rs` (`ArchForward`, `ArchScratch`, `ArchLoader`, `ArchKvLayout`) are empty, and `M/arch/{qwen35moe,gemma4}.rs` are re-export placeholders. A model is "wired" by (a) a `ModelArch` tag, (b) a `ModelConfig` parse, (c) a layer loader, (d) `if is_gemma4` style branches inside the Qwen-named entry points plus parallel `*_gemma4` bodies, and (e) engine-side dispatch in `state.rs` for batched decode/verify and the MTP drivers. `ModelArch::from_arch_str` (`config.rs`) maps `qwen35moe`, `qwen35`, `gemma4`, `minicpm5`, `llama`, `qwen4exp` and `inkling2_loop` to their own tags; any other arch string becomes `ModelArch::Other` and falls into the Qwen forward path.
- The driver (`state.rs`) owns request lifecycle, slots, admission, chunking, sampling, grammar mask, stop conditions, radix match/publish and GPU cache construction. A forward owns: embedding, layer stack, attention/GDN/MoE ops, writes of KV and GDN state into the caller's `GpuSessionCache`, `session.pos` advance, and the logits/argmax tail (sections 2-3).
- Distinct forwards in current code (section 4): cold prefill, prefill-from-position (chunk 2+ AND radix-hit replay, same function), single-session decode (logits / fast-argmax / logprobs variants of one body), batched N x 1 decode, single-session M-token verify, batched N x M verify, plus draft forwards (Qwen MTP head, Gemma 4 MTP head, DFlash draft) and a ViT forward spliced inside prefill. Qwen and Gemma 4 share the prefill/decode entry names (Gemma 4 diverted inside); batched decode/verify are separate functions per arch.
- Invariants a new model must keep (section 5): `session.pos` is the physical token count and the attention span; RoPE position is `pos + mrope_position_delta` for Qwen decode/verify; every forward writes KV for its rows before reading; GDN state is advanced by every forward and verify must leave per-token snapshots for rollback; page size is 64; batched forwards must reproduce solo results (equivalence tests, section 10).
- Enabling a new arch touches roughly: `config.rs`, `laiath-model/src/arches.rs`, `weights.rs`, the Qwen entry points (branch), `lib.rs` init gates, `state.rs` dispatch, plus kernels if shapes fall outside the hard-wired set (sections 6-8).

## 2. Boundary: driver vs forward

| Concern | Owner | Evidence |
|---|---|---|
| Request lifecycle, slot map, command channel, one tick = decode/verify/draft work then one prefill chunk per Prefilling request | driver | `state.rs` (`driver_loop`, its prefill call, `run_prefill_chunk`) |
| Prefill chunking (chunk size, which tokens go to which call) | driver + scheduler; arch default chunk in `laiath-model/src/arches.rs` `default_prefill_chunk_size` (qwen35moe 4096, qwen35 4096, gemma4 2048, else 512) | `state.rs`; `laiath-model/src/arches.rs` (`default_prefill_chunk_size`) |
| Choosing which forward to call (cold vs from-pos vs radix replay vs fallback) | driver | `state.rs` (call sites for radix-hit replay, paged chunk 2+, paged cold chunk 1, non-paged chunk 2+, non-paged multi-chunk chunk 1 and single-shot) |
| Radix match, GDN snapshot capture at chunk end, publish at finalize | driver (calls `GpuSessionCache` helpers) | `state.rs` (`capture_snapshot_at_chunk_end`, `finalize`, `rt_clone.insert`) |
| Sampling, grammar mask, EOS handling, thinking-budget token forcing, text emission | driver; the forward only returns logits or a device argmax | `state.rs` (fast greedy path; logits + `sample_logits`) |
| Verify accept/reject, bonus token, rollback calls, draft-KV pos reset | driver | `state.rs` (`step_spec_verify`, batched verify) |
| Paged block-table growth before a forward writes | driver (`ensure_paged_block_capacity*`) | `state.rs` |
| Embedding lookup (host dequant of `token_embd`), layer loop, final norm, LM head, argmax/logprobs kernels | forward | `qwen/prefill.rs`, `qwen/decode.rs` |
| Writing KV / GDN / conv state into the cache it is handed, advancing `session.pos` | forward | `qwen/prefill.rs`; `qwen/decode.rs`; `gemma4/decode.rs` |
| ViT forward + splice of image embeddings into the embedding buffer | forward (inside prefill), driver supplies `PendingVitSplice` rows | `qwen/prefill.rs`; `qwen/mrope.rs` |
| MoE expert residency under SSD offload | forward calls pool lookups; policy resolved at init | `lib.rs` |

### 2.1 What the driver hands every forward

`weights: &ModelWeights`, token ids (a chunk, one token, or M tokens), `session: &mut laiath_cache::cache::Session` (`laiath-cache/src/cache.rs`: `pos`, `mrope_position_delta`, `mrope_positions`, `max_context`), `gpu: &GpuDevice`, and `Option<&mut GpuSessionCache>` (`session_cache.rs`). Batched forwards take parallel slices `&mut [&mut Session]` / `&mut [&mut GpuSessionCache]`; verify additionally takes a `&mut GdnPertokPool` and per-session pool slot indices (`qwen/verify.rs`). There is no block-table argument: block tables live inside `GpuSessionCache` (`fa_block_tables`, `fa_block_tables_dev`, `session_cache.rs`), set up by the driver before the call.

### 2.2 State and who allocates / frees it

| State | Lives in | Allocated / freed by |
|---|---|---|
| `Session.pos`, `mrope_position_delta`, `mrope_positions`, `max_context` | `Session` (`laiath-cache`) | driver creates; forward mutates `pos` (and `mrope_position_delta` in cold prefill, `qwen/prefill.rs`) |
| FA KV (bf16 paged pool, block tables) | `GpuSessionCache.fa_backing` + `fa_block_tables*` (`session_cache.rs`); pool is engine-wide `SharedKvBacking` | driver: `allocate_paged_blocks` / `ensure_paged_block_capacity*` / `from_radix_hit`; released in `Drop` (`session_cache.rs`) |
| TQ / OSCAR packed KV | `fa_kv_*_tq`, `fa_kv_*_oscar`, `fa_backing_tq/oscar` (`session_cache.rs`) | driver enables (`enable_turboquant` / `enable_oscar`, `state.rs`) |
| GDN recurrent + conv state (f32, plus bf16 shadow) per GDN layer | `gdn_states`, `gdn_conv_states`, `gdn_states_bf16`, `gdn_conv_states_bf16` (`session_cache.rs`), indexed by `gc.sub_idx(il)` (rank among same-type layers) | `GpuSessionCache` construction; forward writes (`qwen/prefill.rs`) and swaps buffers in chunk 2+ |
| GDN radix snapshots | `GdnStatePool` slots: `live_gdn_slot`, `pending_snapshots` (`session_cache.rs`) | driver captures (`capture_snapshot_at_chunk_end`); `Drop` decrements refs |
| GDN per-token verify snapshots | engine-owned `GdnPertokPool` (not per session), slot per in-flight session (`M/gdn_pertok_pool.rs`) | driver passes the pool; verify writes, `rollback_gdn_to_committed` reads (`session_cache.rs`) |
| Qwen MTP head KV | `MtpScratchBuffersQwen35Moe.kv` in `MtpScratchPool`, paged by `gc.mtp_block_table*` (index-aliased to FA block ids) | driver acquires pool slot at admission; `set_kv_pos` rollback (`M/mtp_qwen.rs`) |
| Gemma 4 SWA ring slot | `GpuSessionCache.swa_ring_slot`; SWA layers use a small modulo-ring slab, physical slot `swa_ring_slot * S + P % S` (`session_cache.rs`) | claimed at construction, released in `Drop` (`session_cache.rs`) |
| Scratch (`ScratchBuffers`): per-call activations | `gc.scratch` (decode, seq 1), `gc.chunked_scratch` (prefill_from_pos), `gc.multi_scratch` (batched decode/verify), `gc.scratch_batched` (solo verify) (`session_cache.rs`); cold prefill takes/offers a process-wide spare (`qwen/prefill.rs`) | lazily allocated by the forward on the (first) cache it is given |

Ownership invariant for FA block refs: session holds +1 per unique BlockId, finalize transfers +1 to the radix entry, `Drop` releases the session's +1 (`session_cache.rs`).

## 3. How a forward is selected (dispatch mechanism)

1. Typed tag: `ModelArch { Qwen35Moe, Qwen35Dense, Gemma4, MiniCpm5, Llama, Qwen4Exp, Qwen4Moe, Inkling2Loop, Other }` from `general.architecture` (`config.rs`). `ModelConfig::is_gemma4()` is `gemma4.is_some()` (`config.rs`); the forward code branches on it, not on `ModelArch`.
2. Inside the Qwen-named entry points: `forward_qwen` (`qwen/prefill.rs`), `prefill_with_cache_qwen`, `prefill_from_pos_qwen`, `decode_step_impl_qwen` (`qwen/decode.rs`) call `arch_dispatch::is_gemma4(weights)` (`M/arch_dispatch.rs`) and tail-call the `*_gemma4` body. The driver therefore calls ONE name (`forward::int4::prefill_with_cache`, `prefill_from_pos`, `decode_step_fast`, ...) for both arches.
3. Batched decode, verify and the spec drivers are dispatched in the driver instead: `state.rs` picks `batched_decode_n_sessions_gemma4` vs `batched_decode_n_sessions_lp`; the verify/draft arms call `batched_verify_n_sessions_m` (Qwen, `state.rs`) or `verify_seq_gemma4` / `batched_verify_n_sessions_m_gemma4` (`state.rs`). Gemma 4 MTP has its own driver arms (`state.rs` standalone/scheduler).
4. Layer loader: `load_layer_impl` (`weights.rs`) is a two-way `if arch == "gemma4"` else Qwen.
5. Per-arch FFN inside the Qwen layer loop: `ffn_forward` (`qwen/layer_dispatch.rs`) chooses `dense_mlp_forward` when `layer.dense_mlp.is_some()` else `moe_forward_qwen`. Gemma 4 also sets `dense_mlp`, but never reaches this function (doc `qwen/layer_dispatch.rs`).
6. Four lifecycle drivers exist, all calling the same forwards: the scheduler driver (default), and blocking bypass drivers selected at admission: legacy Qwen MTP (`state.rs`, via `generate_speculative_soa`), Gemma 4 MTP standalone, DSpark, DFlash2 at `max_concurrent == 1`. Eligibility predicates are in the spec docs.
7. Stale text to ignore: `M/forward/mod.rs` ("create `model/forward_<name>.rs`, add a named-import block") and `M/arch/mod.rs` ("empty stubs... PR-3..PR-10") describe a planned decomposition that is not what the code does.

**Design note (architecture rule vs. current code).** `docs/architecture/authoritative-architecture.md` §6 rule 8 says architectures are peers: a new arch adds a `ModelArch` variant, an `arch::<name>` peer module and implements the four `Arch*` traits (`ArchForward`, `ArchScratch`, `ArchLoader`, `ArchKvLayout`), with dispatch by typed `match arch_tag()` and no `is_gemma4`-style boolean branches. Today those four traits are empty (`model/arches.rs`) and `model/arch/*` are placeholders, so every existing arch is wired through the `is_gemma4` / Qwen-entry-point branches described in section 3. A new model should follow the rule where it can (typed `match arch_tag()` at any NEW dispatch site, keep arch-specific bodies in their own module) and treat extending the `is_gemma4` branches as the current-code fallback, not as the intended design. This mismatch is a known gap (section 11).

## 4. Forward inventory

Notation: "cache" = `GpuSessionCache`; "S" = number of sessions; "M" = rows per session. Qwen35 = `qwen35moe` and `qwen35` (dense) share every body; the dense/MoE difference is `ffn_forward` only. Positions: Qwen = `[T,H,W]` axes (3 i32 per row, `buf.positions` row-major by axis); Gemma 4 = scalar per row.

### 4.1 Qwen35 (MoE and dense)

| Forward (file) | Purpose | Batch shape | Cache precondition | Outputs | State mutated | Driver call site |
|---|---|---|---|---|---|---|
| `prefill_with_cache_qwen` (`qwen/prefill.rs`; alias `prefill`/`prefill_with_cache`) | cold prefill / first chunk | 1 x chunk (one call may be the whole prompt) | `session.pos == 0`; `seq_len <= max_context`; paged cache with blocks allocated by driver | `ForwardResult`: last-token `logits` (`vocab`), `hidden_state` (last row, post-final-norm), `all_hidden_states` (every row, post-final-norm, D2H) | FA KV rows `[0,seq)` written to paged pool; final GDN state + conv state written to `gc.gdn_states[..]`/`gdn_conv_states[..]` (+ bf16 shadows); `session.pos = seq_len`; `session.mrope_position_delta` set | paged cold: `state.rs` (`prefill_with_cache`); single-shot non-paged: `prefill` with `gpu_cache=None` (image-bearing and DFlash2/bypass-pool variants have their own call sites in `state.rs`); MTP/DSpark/DFlash2 bypass drivers call it directly |
| `prefill_from_pos_qwen` (`qwen/prefill.rs`) | chunk 2+ of a chunked prefill AND replay of the suffix after a radix hit | 1 x chunk | `session.pos == start_pos`; `start_pos + len <= max_context`; prior positions already in KV + GDN state (cold earlier chunk, or `from_radix_hit` + forked GDN slot, see the doc comment in `qwen/prefill.rs`) | same `ForwardResult`; `logits`/`hidden_state`/`all_hidden_states` are EMPTY/None only if env `LAIATH_SKIP_LM_HEAD` is set; the only setter is the bench driver (`laiath-bench/src/int4_pure.rs`), never the server path, so every server chunk pays the final norm + LM head + hidden D2H | KV rows `[start_pos, start_pos+len)`; GDN state via buffer swap with `gc`; `session.pos = start_pos + len`; caches chunk scratch into `gc.chunked_scratch` | radix replay `state.rs`; paged chunk 2+; non-paged chunk 2+; non-paged multi-chunk chunk 1 (`start_pos = 0`, to keep one bf16 KV precision path) |
| `decode_step` / `decode_step_fast` / `decode_step_fast_logprobs` over `decode_step_impl_qwen` (`qwen/decode.rs`) | one AR token | 1 x 1 | `pos > 0`; paged cache | `ForwardResult`: `next_token` (device argmax, optional EOS mask), `logits` only if `want_logits` (default `decode_step` path), `hidden_state` if `want_hidden`, `logprobs` (chosen + top-k, k <= 20) if `want_logprobs` (`forward_result.rs`) | one KV row at `pos`; GDN state advanced in place; `session.pos += 1` | `run_decode_step` in `state.rs` (fast greedy / logprobs path; `decode_step` for sampling or grammar, which passes `grammar_mask` for the optional sparse LM-head gather in `decode.rs`) |
| `batched_decode_n_sessions_lp_qwen` (`qwen/batched_decode.rs`, plus a non-lp wrapper) | N concurrent AR tokens in one pass | S >= 2 (asserted) x 1 | every session `pos > 0`, paged bf16 KV, bf16 shadows allocated | `BatchedDecodeResult { next_tokens, logprobs }` | each session: one KV row, GDN state, `pos += 1`; scratch on `gpu_caches[0].multi_scratch` | `state.rs` |
| `fast_batched_verify_qwen` (`qwen/verify.rs`) | solo spec verify of M tokens `[last_confirmed, d0..d_{k-1}]` | 1 x M; `m == 1` short-circuits to `decode_step_fast` | `pos_start > 0`, `pos_start + m <= max_context`; `pool` slot < `pool.slots()` | `BatchedVerifyResult { next_tokens[M], hidden_states[M] }` (argmax per row; hidden post-final-norm if `want_hidden`) | KV rows `[pos, pos+m)`; GDN state advanced over all M rows; per-token GDN/conv snapshots into `GdnPertokPool` slot; `session.pos += m`; caller rolls back | `state.rs` (MTP solo); DFlash2 `dflash2.rs`; DSpark `dspark.rs` |
| `batched_verify_n_sessions_m_qwen` (`qwen/verify.rs`) | N x M verify in one pass | S >= 1 (asserted; N=1 also takes this path) x M, all sessions same M; `S*M` rows | as above, pairwise-distinct pool slots, bf16 shadows | one `BatchedVerifyResult` per session | per session as the solo verify; `pos += m` each | `state.rs`; DFlash2 `dflash2.rs` |
| `prefill_streaming_qwen` (`qwen/streaming.rs`) | prefill with Flash-MoE ExpertCache streaming | 1 x prompt | `pos == 0` (asserted) | `ForwardResult` | legacy non-paged `session` | NONE: no caller in `laiath-engine`/`laiath-api` (grep); only re-exports (`arch/qwen35moe.rs`) |
| `forward_qwen` (`qwen/prefill.rs`) | cacheless single pass, last-token logits | 1 x prompt | none | `ForwardResult` | none (no cache) | NONE in the engine (bench/test only) |

### 4.2 Gemma 4

| Forward (file) | Purpose | Batch shape | Cache precondition | Outputs | State mutated | Driver call site |
|---|---|---|---|---|---|---|
| `prefill_with_cache_gemma4` (`gemma4/prefill.rs`) | cold prefill / first chunk, per-layer: layer forward then paged KV write | 1 x chunk | `pos == 0`; `gpu_cache` expected `Some` | `logits` (softcapped), `hidden_state`, `all_hidden_states: None` | paged KV (`kv_stride` per layer: SWA 8x256, FA 2x512); `pos = seq_len` | via `prefill_with_cache_qwen` dispatch (`qwen/prefill.rs`); `state.rs` (Gemma 4 MTP standalone) |
| `prefill_from_pos_gemma4` (`gemma4/prefill.rs`) | chunk 2+ / radix replay | 1 x chunk | `pos == start_pos`; requires `Some(gpu_cache)` | `logits` for the last row EVERY chunk (no skip flag), `hidden_state` | KV `[start_pos, +len)`; `pos = total_seq_k` | `prefill_from_pos_qwen` dispatch (`qwen/prefill.rs`); `state.rs` |
| `prefill_fullseq_moe_gemma4` (`gemma4/prefill.rs`) | layer-outer / chunk-inner prefill, MoE tail once per layer over the whole sequence | 1 x whole prompt | `pos == 0`, cold, no radix hit, `--no-mtp`; env `LAIATH_GEMMA4_FULLSEQ_MOE=1` (default off, `gemma4/mod.rs`); `lib.rs` widens the scheduler chunk to `max_ctx` | as `prefill_with_cache_gemma4` | as above | `qwen/prefill.rs` |
| `forward_gemma4_prefill` (`gemma4/prefill.rs`) | cacheless forward | 1 x prompt | none | `logits` only | none | `forward_qwen` dispatch; no engine caller |
| `decode_step_gemma4` (`gemma4/decode.rs`) | one AR token | 1 x 1 | `pos > 0` (asserted), `Some(gpu_cache)` and bf16 paged backing | `next_token` (device argmax, `opts.mask_eos`), `logits` iff `want_logits`, `hidden_state` iff `want_hidden`; `logprobs` is always `None`; ignores any grammar mask | KV row at `pos`; `pos = pos + 1` | `decode_step_impl_qwen` dispatch (`qwen/decode.rs`) from `run_decode_step` |
| `batched_decode_n_sessions_gemma4` (`gemma4/batched_decode.rs`) | N x 1 AR | S >= 2 | all `pos > 0`, paged | `Vec<BatchedVerifyResult>` (one token each), greedy only | KV row + `pos += 1` per session | `state.rs` (greedy, no logprobs) |
| `verify_seq_gemma4` (`gemma4/verify.rs`) | solo M-token verify; `session.pos == start_pos` (asserted) | 1 x M | `start_pos > 0`; flag `skip_seed_kv_write` preserves the prefill-written K/V of row 0 on the first round | per-row argmax + optional hidden | writes M KV rows up front; `pos = start_pos + M`; caller resets `pos` on reject (no GDN, no draft KV) | `state.rs` |
| `batched_verify_n_sessions_m_gemma4` (`gemma4/verify.rs`) -> `batched_verify_n_m_gemma4` (`gemma4/batched_decode.rs`) | N x M verify; `m == 1` delegates to batched decode (`gemma4/verify.rs`) | S >= 2 (assert) x M, same M | `pos > 0`, `pos + m <= max_context` | per-session `BatchedVerifyResult` | per-session KV rows + `pos += M` | `state.rs` |

The doc comment on `batched_verify_n_sessions_m_gemma4` (`gemma4/verify.rs`) still says "Phase 1: per-session loop"; the body delegates to the flattened N x M forward (norms, MLP/MoE, LM head and argmax run at M_total rows). Attention is still a per-session loop: each session runs the complete `gemma4_attn_paged_io` block at `seq_q = M` (`gemma4/batched_decode.rs`). Trust the body.

### 4.3 Draft forwards (consume target hidden states, produce candidate tokens)

| Forward (file) | Purpose | Shape | Input state | Output | Mutates | Call site |
|---|---|---|---|---|---|---|
| `mtp_prefill_soa` (`M/mtp_qwen.rs`) | build the 1-layer MTP KV from the target's prefill hidden states: for t in 0..seq-2: embed(tok[t+1]) + hidden[t] -> FC -> head layer -> KV at t | 1 x (seq-1), batched pass above `LAIATH_MTP_BATCHED_PREFILL_MIN_M` (default 65) | `all_hidden` accumulated by the driver on EVERY target chunk (`state.rs`) | none (`kv_pos = seq-1`) | MTP KV, `kv_pos` | `step_spec_mtp_prefill` `state.rs` |
| `mtp_draft_step_soa` / `mtp_draft_step_chained` (`M/mtp_qwen.rs`) | one draft token; chained variant keeps the previous argmax on device | 1 x 1 | previous hidden (host for step 0) | draft token (`argmax_out[slot]`) | MTP KV (one row), `kv_pos` | `step_spec_draft` `state.rs` |
| `batched_mtp_draft_step_n_sessions` (`M/mtp_qwen.rs`) | N-session draft step | S >= 2 x 1 | per-session MTP KV + hidden | tokens | per-session MTP KV | `state.rs` |
| `mtp_draft_step_gemma4_soa[_with_embed]` (`M/drafts/gemma4_mtp.rs`) | Gemma 4 draft: embed -> pre_projection -> 4 layers cross-attending MAIN's K/V (layer 28 SWA for head layers 0-2, layer 29 FA for layer 3) -> LM head -> softcap -> argmax | 1 x 1 | `MtpMainKvSideChannel` into MAIN's paged pool; `kv_seq_k` freezes the K slab for chained K=2 | token + hidden (`mtp_post_projection_host`, for chaining) | none (no draft KV) | `state.rs` |
| `batched_mtp_draft_step_gemma4_n_sessions` (`M/drafts/gemma4_mtp.rs`) | N-session Gemma 4 draft | S x 1 | side channels | tokens | none | `state.rs` |
| `dflash_forward` / `dflash_forward_batched` / `dflash_ingest_ctx` (`M/drafts/dflash.rs`) | 5-layer non-causal cross-attention draft over tapped target hiddens (DSpark, DFlash2, DFlash1 driver) | 1 x block, or S x block (batched requires `q_len == max_q_len` and shape 32/8/128) | target hiddens captured by `set_extract_layers_gpu_bf16[_batched]` during the target forward (`qwen/phase_state.rs`) | draft hidden rows | draft ctx K/V cache (`DFlashCtxCache`) | `dflash2.rs`, `dspark.rs`, `dflash.rs (driver)` |

Qwen3 dense (`M/dense.rs`, `dense_prefill`) is the DFlash1 target only; no engine caller.

### 4.4 Vision and logprobs (not separate entry points)

- ViT: `vit_forward_one_image(vit_weights, gpu, &VitImageInput)` (`M/vit_forward.rs`) runs INSIDE `prefill_with_cache_qwen` / `prefill_from_pos_qwen`: for each `PendingVitSplice` (fields `splice_start`, `splice_len`, `full_splice_len`, `embedding_row_offset`, optional `cached_embedding`, `qwen/mrope.rs`) the merged embedding rows overwrite the placeholder rows of the host embedding buffer before it is uploaded (`qwen/prefill.rs`). Gemma 4 bails on non-empty `pending_vits` (`qwen/prefill.rs`). The driver gates images on `supports_vision()` (`state.rs`).
- Logprobs: `decode_step_fast_logprobs` (single session) and the `want_logprobs_flags` argument of the batched Qwen decode; both use the `laiath_logprobs_topk_rows` device kernel and return chosen + top-k only (`forward_result.rs`). No logprobs path exists for Gemma 4 or for verify.

## 5. Invariants a new model must preserve

### 5.1 Positions
- `session.pos` = physical tokens processed; it is the KV slice length and attention span. Each forward advances it itself on success (table in 4.1/4.2); verify advances by M and the CALLER resets it on rejection (`rollback_gdn_to_committed` sets `session.pos = verify_start_pos + commit_idx + 1`, `session_cache.rs`; Gemma 4 driver resets `pos`).
- Qwen decode RoPE position = `pos + session.mrope_position_delta` on all 3 axes (`qwen/decode.rs`); verify rows use `pos + mrope_position_delta + j` (`qwen/verify.rs` per `continuous-batching.md`). `mrope_position_delta = (max_axis_pos + 1) - seq_len`, write-once in chunk 1 (from the full precomputed table `session.mrope_positions` when present) and `0` without images (`qwen/prefill.rs`). Chunk 2+ slices `[start_pos, start_pos+len)` out of `session.mrope_positions`. Gemma 4 uses plain `pos` (`gemma4/decode.rs`); there is no M-RoPE on Gemma 4.
- The Qwen MTP head is driven with `mrope_delta = 0` (`state.rs`).

### 5.2 KV write before read
Each layer writes the new rows into the paged pool, then the SDP reads `[0, pos+rows)`. Chunk 2+ reads earlier chunks' K/V back from the paged bf16 pool while the single-shot cold path attends in f32 internally. Consequence documented in the driver: a multi-chunk prompt must use `prefill_from_pos` for chunk 1 on the non-paged fallback so every chunk shares one bf16 KV write+read path (`state.rs`). Verify writes ALL M rows' KV before accepting; rejected rows are overwritten by the next round.

### 5.3 GDN state (hybrid models)
- Every forward that processes tokens must leave `gdn_states[i]` / `gdn_conv_states[i]` equal to the state after its last row (cold: write-back at `qwen/prefill.rs`; chunk 2+: swap with scratch buffers; decode: in place). The bf16 shadows are the canonical carrier on the bf16 path and the f32 buffers are flushed lazily before radix snapshot capture (`gdn_f32_shadow_dirty`, `session_cache.rs`).
- Verify must write per-token snapshots (state after each of the M rows plus conv rows) into the `GdnPertokPool` slot; commit of `accepted+1` rows = copy snapshot `commit_idx = accepted` back (`rollback_gdn_to_committed`, `session_cache.rs`). The slot lifetime is intra-round only; slots passed to one batched call must be pairwise distinct (`qwen/verify.rs`). A no-snapshot replay mode exists for DSpark (`gdn_replay_next_verify`, `commit_gdn_replay`, `session_cache.rs`).
- A model without GDN (Gemma 4) has no GDN state, no per-token snapshots and no rollback beyond `session.pos`; `GdnGeometry::NONE` (`laiath-cache/src/cache.rs`) and `ModelConfig::gdn_geometry()` (`config.rs`).

### 5.4 When logits are materialized
Cold and from-pos prefill return last-row logits plus all post-final-norm hidden rows on every chunk (`qwen/prefill.rs`; Gemma 4 returns last-row logits and last hidden). The driver keeps hidden rows only for MTP (`state.rs`) and uses logits only for the final chunk. Decode returns a device argmax by default; full logits only for sampling/grammar (`state.rs`). Verify never returns logits, only per-row argmax (+ hidden).

### 5.5 Padding, alignment, size limits (as implemented)
- Page size is fixed at 64 tokens (`lib.rs`); the batched/cascade SDP requires `page_size == 64` (`continuous-batching.md` section 3.2).
- Dense GEMM prefill M is bucketed up to a multiple of 256 (clamped to the chunk size) for Gemma 4 and used by Qwen prefill scratch (`gemma4/mod.rs`, `qwen/prefill.rs`); final-chunk M therefore need not repeat across prompts.
- Quant matvec thresholds: Q4_0 DPAS GEMM when `m >= 16` and `nrows,ncols % 32 == 0` (`M/utils.rs`); multi-M bf16-in matvec for 2 <= m <= 15; verify LM head chunks of at most 32 rows (`qwen/verify.rs`).
- Cascade/batched-tail SDP: `n <= 8` shared-prefix, `m <= 4` (`CASCADE_VERIFY_M = 4`, `M/utils.rs`), `MAX_CASCADE_N = 16`, `MAX_CHUNK_TOTAL = 256`. Outside these the per-session SDP loop runs (correct, slower).
- `embed_lookup` supports only Q4_0, Q8_0 and Q4_K token embeddings (`M/utils.rs`).
- Spec widths: Qwen MTP draft depth `k` 1..=8 and verify list truncated to 16 sessions (`mtp-speculative-decoding.md`, `continuous-batching.md` section 4); Gemma 4 `k` in {1,2} (`LAIATH_GEMMA4_MTP_K`, `state.rs`); DSpark verify width <= 16 (`config.rs`); DFlash2 verify width = `LAIATH_DFLASH2_VERIFY_WIDTH` (default 3 for solo qwen4moe, clamped to the draft `block_size` of 8; m-row verify kernels cover 2..8 rows). For muse-glimmer the drafter `block_size` may be 2..16 and the width is 2..`block_size` (default 3), served by the muse-only m-row verify entries for m 1..16 (`dflash-speculative-decoding.md` section 14).

### 5.6 Determinism and equivalence (what must not flip, what must be bit-equal)
Equivalence between paths (batched vs solo, chunked vs one-shot, verify vs AR, an optimized kernel vs the base build) is judged on the greedy token: at every compared position whose top-1 / top-2 logit margin is above the near-tie margin, the argmax must be the same. That is what the tests below assert (argmax-token equality with a near-tie margin, not logit bit-identity). Bitwise equality is required only by a determinism contract, where timing picks the path and anything less makes the same request non-repeatable: batched multi-session AR decode under `DecodeOrderM` (row r equal to the seq=1 kernel, `docs/architecture/authoritative-architecture.md`), and inside a speculative-verify launch row r independent of the verify width, of its position and of the other rows, plus run-to-run determinism. A verify row kernel is not required to be bit-equal to the m=1 kernel (`.claude/agents/kernel-perf-optimization.md` Step 1).
- Chunked prefill == one-shot prefill argmax, continuity across a chunk boundary (next 16 greedy tokens after a chunked prefill equal those after a one-shot prefill, near-tie rule as in `cb_batch_n_m_verify_paged_equiv_test.rs`, margin 3.5 from the measured 1.65 max logit deviation): `laiath-core/tests/prefill_continuation_test.rs` (`prefill_continuation_matches_full_prefill_argmax`, `gdn_state_continuity_across_chunk_boundary`), `prefill_determinism_test.rs`, `prefill_determinism_8k_test.rs`, `gdn_chunk_continuity_matrix_test.rs`. Prefill K/V and GDN state are not bit-identical across prefill call lengths (on Qwen3.6 UD-Q4_K_M any call of 65+ tokens takes the per-expert oneDNN MoE arm, `layers/moe_qwen.rs`, threshold `utils.rs`), so these tests compare tokens, not state bytes.
- Qwen batched AR decode == solo: `laiath-core/tests/cb_batch_n_ud_equiv_test.rs`.
- Qwen N x M verify == solo `fast_batched_verify`: `cb_batch_n_m_verify_paged_equiv_test.rs`, `laiath-engine-base/tests/qwen_verify_parity.rs`; M-invariance (first MA rows of an MB verify equal an MA verify and sequential AR): `qwen_verify_m_invariance.rs`.
- Batched MTP draft == sequential: `cb_batch_n_m_draft_paged_equiv_test.rs`; DFlash2 batched draft == sequential: `dflash2_draft_batched_equiv_test.rs`.
- Gemma 4: fused M-row verify == chained decode (`gemma4_verify_parity`), batched verify (`gemma4_batched_verify_equiv`), batched decode (`gemma4_batched_decode_equiv`), N x M flatten (`gemma4_nxm_flatten_equiv`) in `laiath-engine-base/tests/gemma4_verify_parity.rs`.
- Kernel-level GDN: `laiath-kernels/tests/gpu_gdn_batch_n_m_test.rs`, `gpu_gdn_split_expand_nx_test.rs`, `gpu_gdn_verify_f32state_test.rs`.
Most of these tests are GPU/GGUF gated (`--ignored`, env GGUF paths); none runs on a model without weights.

Near-tie logit flip check (the per-round accuracy gate of a perf session for non-bitwise kernel or policy changes,
`.claude/agents/references/plan-epic-and-stage-modes.md` anchor `perf-round-accuracy`; also step 2 of a cross-kernel
check). It compares the optimized build with the base build on the same box, with prefill made deterministic
(`LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1`):
- Prompts: 50-100 contexts cut from base-build transcripts of a task set (e.g. BFCL multi-turn cases cut at
  several turns, with tool definitions, tool results and history; some cuts inside an assistant reply, not only at
  turn starts, whose first tokens are fixed structure), preferring positions where the base margin is small, plus a
  few long contexts. The full task set is not run.
- Positions per prompt: the last prefill position and 32 decode steps, teacher-forced (both builds are fed the base
  tokens, so a flip at one step does not change what later steps compare); with DFlash2 width 8 that is 4 verify
  rounds. Long tail: 8-16 of the prompts run 256 decode steps, recorded only (no threshold). Measured on BFCL
  (DFlash2, 2026-12-25), the flip rate per position is flat over the first 128 steps for a kernel with direct error
  (first divergence median ~35 tokens, 46% within 32), while a very small error that builds up in the KV cache / GDN
  state flips nothing in the first 16 steps and mostly after 128; the tail is there to see that build-up.
- Path coverage: the decode steps go through the changed path. For a speculative verify change force the verify width
  to the draft block and run several sessions at once so every row-count class the change touches is reached (e.g.
  DFlash2 width 8 x 4 sessions = 32 rows); a solo m = 1 run does not exercise a verify row kernel.
- Pass: no flip at a position whose base top-1 / top-2 margin is at or above 2.0 (the low end of the near-tie
  margins the tests above use; numeric-noise flips in published studies sit at margins of 0.375 or less); flips
  below it are allowed. Report the number of flips, the base margin of each and their median, plus the flip count
  and max |delta logit| per step index, 32-step part and long tail (recorded, no threshold; a rise with the step
  index points to build-up in the state). The 2.0 is to be re-calibrated from measured flip margins (#498).
- Runs once per round, at the round's full test, and only for a batch with a non-bitwise kernel or a policy change.
  The base logits are recorded once at the round's start build and reused by every bisect step, so a bisect step
  runs only the optimized side.
- It does not see a small bias that never flips a token, or a draft acceptance change: acceptance is in the perf
  points, and BFCL (optional tier2) stays the guard at release level.

## 6. What a model must provide

### 6.1 Registration and config
- A `ModelArch` variant and `from_arch_str` arm (`config.rs`); typed peers in `M/arches.rs` and string-keyed defaults in `laiath-model/src/arches.rs` (`default_prefill_chunk_size`, `supports_thinking`, `supports_tools`, blessed chat-template hashes). Unregistered arch = `Other`: chunk size 512, no thinking, no tools.
- `ModelConfig::from_gguf` (`config.rs`): `hidden_size`, `n_layers` (trailing `nextn` blocks excluded and recorded as `mtp_block_idx`), `n_heads`, `n_kv_heads`, `head_dim`, `rms_eps`, `vocab_size`, `rope: RopeArms` (+ `mrope_section` for the Qwen archs), `layer_types` (`gdn` presence + `full_attention_interval`, or Gemma's `sliding_window_pattern`), and optional sub-configs `gdn: GdnConfig`, `moe: MoeConfig`, `gemma4: Gemma4Config`.
- GDN geometry is read, not hard-coded, and asserted at load: `n_v_heads % n_qk_heads == 0`, `inner_size == n_v_heads * s_v`, `2*n_qk_heads*s_k + n_v_heads*s_v == blk.0.attn_qkv` width (`config.rs`).
- `scratch.rs` calls `config.moe()` unconditionally, so a model with no experts needs a placeholder `MoeConfig` (Qwen35Dense synthesizes a single-expert one, `config.rs`).

### 6.2 Weights layout
- Layer tensors load into per-layer arenas and are converted to SOA planes (`convert_layers_q8_to_soa`, `lib.rs`): Q4_0/Q8_0 SOA pairs and `KQuantSoa::{Q4K,Q5K,Q6K,Q8_0}`; dtype codes in dispatch: 2 Q4_0, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K (`lib.rs`, `M/utils.rs`). `quant_matvec_batched_soa_kq` (`M/utils.rs`) is the projection entry for any M; `quant_matvec_bf16in_kq_m` is the multi-M decode/verify entry.
- `LayerWeights` carries the union of both arches' fields (`weights.rs`): `gdn`/`fa` options, `moe`, `dense_mlp`, Gemma extras (`ffn_norm`, `post_ffw_norm*`, `layer_scalar`, `gemma4_router`). A new arch either reuses these or adds fields here.
- The loader is a name-keyed dispatcher (`weights.rs`); the Qwen body is `load_layer_impl_qwen`, Gemma `load_layer_impl_gemma4`.

### 6.3 Mandatory vs optional forwards
Mandatory for serving: cold prefill, prefill-from-position, single-session decode (all three are reached by the scheduler for every request). Optional, each with its own gates: batched decode (falls back to per-session `run_decode_step`, `state.rs`), spec verify/draft (only with a draft head; fall back to AR), vision (ViT inside prefill), expert offload, radix reuse (needs `from_radix_hit` + snapshot capture for GDN models), TQ/OSCAR KV (needs a Qwen-style paged-KV forward), grammar (needs the logits-returning decode).

### 6.4 Init-time and admission-time refusals (current)
| Check | Site |
|---|---|
| Dense-FFN arch + `LAIATH_STREAM_WEIGHTS=1` or SSD offload -> `ConfigUnsupported` | `lib.rs` |
| Gemma 4 + NVMe offload + `max_concurrent >= 2` -> `ConfigUnsupported` | `lib.rs` |
| `--dspark-draft` with MTP / DFlash2 / non-Qwen35 arch / `block_size+1 > 16` | `config.rs`, `lib.rs` |
| `--dflash2-draft` with MTP / DSpark / arch != `Qwen35Dense` / not a DFlash2 checkpoint | `lib.rs` |
| `--mmproj` on an arch without `supports_vision()`, hidden-size mismatch or merge-size mismatch -> weights dropped with a warning, not an error | `lib.rs` |
| Image request on an arch without vision, or without mmproj -> admission rejected | `state.rs` |
| Gemma 4 MTP needs exactly 30 layers with layer 28 SWA and 29 FA; fails at the first MTP request (not at init) | `state.rs` |
| DropKV admits only Qwen35Dense (None/MTP/DFlash2) and Qwen35Moe (None/MTP); Gemma 4 is not admitted -> rejected | `dropkv_gate.rs`, `state.rs` |
| Tools / thinking requests rejected at the API for arches whose `supports_tools` / `supports_thinking` is false (Gemma 4: both false) | `laiath-model/src/arches.rs`; `laiath-api/src/protocol/openai/handler.rs` |

## 7. Enable-a-new-model checklist

Derived from the most recently registered arch tag, `Qwen35Dense` (ADR-007, commits `0cee94fa8` registration, `fa0e40fd8` loader, `5ebdee566` forward dispatch, `8624fb850` cache geometry, `e0df6e536` kernels, `5227f76b2` dense-FFN fast path, `beaf58be8` MTP). Later enablements (DropKV on the DFlash2 path `303ef8a4e`, DSpark for a MiniCPM-V-4.7-35B-A3B checkpoint `163b7bb65`) added no new `ModelArch` variant.

1. Register the arch: `ModelArch` variant + `from_arch_str` (`config.rs`); add arms to every exhaustive match the compiler flags (`config.rs`, `M/arches.rs`); add string entries in `laiath-model/src/arches.rs` (chunk size, thinking, tools, template hashes). Test pattern: `laiath-engine-base/tests/qwen38_config_test.rs` (`new_qwen35_dense_registered_with_correct_geometry`).
2. Parse config in `ModelConfig::from_gguf`; add load-time asserts for any derived geometry (`config.rs`); synthesize required sub-configs.
3. Write the layer loader (`load_layer_impl_<arch>` + tensor-name table + arena sizing) and wire the dispatch in `load_layer_impl` (`weights.rs`); extend SOA conversion for new dtypes. Smoke: `laiath-engine-base/tests/qwen38_load_smoke_test.rs`.
4. Make the forward reachable (what the code does today; see the design note below): either reuse the Qwen layer loop (Qwen35Dense added only `ffn_forward` dispatch, `qwen/layer_dispatch.rs`, plus FFN edits in `qwen/batched_decode.rs` and `qwen/verify.rs`), or add `forward/<arch>/` bodies and a divert at the four entry points (`qwen/prefill.rs`, `qwen/decode.rs`), plus the arch branch in the batched decode and verify arms of `state.rs`.
5. Cache geometry: derive from config, never from Qwen constants (`ModelConfig::gdn_geometry`, `config.rs`; fix `8624fb850` removed Qwen3.5 constants from `laiath-cache/src/cache.rs`). Check KV allocation sizing in `lib.rs` (per-layer stride, SWA ring, `lib.rs`).
6. Add init refusals for every unsupported combination (pattern: `lib.rs`), and admission refusals for per-request features (`state.rs`).
7. Kernels: confirm each attention/GDN/MoE shape is inside the validated set (section 8); if not, either rely on the per-session fallback (slower) or request a kernel change through the kernel workflow. ADR-007 needed the GDN split/expand generalized from 2x to runtime Nx (`e0df6e536`, test `gpu_gdn_split_expand_nx_test.rs`) and a dense-FFN M<=64 path (`dense_ffn_m64_enabled`, `layers/dense_mlp.rs`).
8. Spec decode (optional): head loader (`MtpHeadWeightsSoa::load_embedded`, dense variant via `head.dense_ffn`), pool sizing, `DropKvArch` row (`dropkv_gate.rs`).
9. CI/profile: add a `workloads/ci-profiles/*.json` profile (the Qwen3.8-27B ones are `Q4_K_M-*-QWEN38-27B*.json`).
10. Gates that must pass before the arch is considered enabled: chunked == one-shot prefill, judged on next-token argmax and the next 16 greedy tokens, not on state bytes (`prefill_continuation_test.rs`, `prefill_determinism_test.rs`, `gdn_chunk_continuity_matrix_test.rs`); batched decode == solo (`cb_batch_n_ud_equiv_test.rs` or `gemma4_batched_decode_equiv`); verify parity and M-invariance (`qwen_verify_parity.rs`, `qwen_verify_m_invariance.rs`, `gemma4_verify_parity.rs`) if a draft head is supported; radix reuse output identity (`laiath-engine/tests/radix_reuse_observability.rs`, `laiath-cache/tests/radix_*`); vision position test if M-RoPE applies (`laiath-engine-base/tests/mrope_position_oracle_test.rs`).

## 8. Reusable building blocks and hard-wired assumptions

Reusable (arch-neutral or shared by both families):
- `GpuSessionCache`, `GdnPertokPool`, `GdnStatePool`, `SharedKvBacking`, `ScratchBuffers` (`session_cache.rs`, `M/gdn_pertok_pool.rs`, `M/gdn_state_pool.rs`, `M/shared_kv_backing.rs`, `M/scratch.rs`); `ForwardResult`/`DecodeOpts` (`M/forward_result.rs`).
- Layers: `fa_forward_qwen` / `fa_forward_kv_only_qwen` / `fa_apply_gate_and_out_qwen` / `fa_forward_kv_only_batched` / `fa_decode_sdp_with_paging` / cascade helpers (`M/layers/attention_qwen.rs`), `gdn_forward` / `gdn_forward_batched_decode` / `gdn_forward_batched_n_sessions` (`M/layers/gdn.rs`), `moe_forward_qwen` and streaming/prefill group-GEMM variants (`M/layers/moe_qwen.rs`), `dense_mlp_forward` (`M/layers/dense_mlp.rs`, SwiGLU for Qwen dense, GeGLU for Gemma), Gemma set `gemma4_attn_paged*`, `moe_forward_gemma4` (`M/layers/attention_gemma4_decode.rs`, `moe_gemma4.rs`). Only the Qwen and Gemma 4 sets exist; there is no generic GQA layer.
- Utils: `embed_lookup`, `quant_matvec_*` dispatchers (`M/utils.rs`).

Hard-wired assumptions a new model can violate:
- FA head shape for the batched/cascade DPAS kernels: `head_dim == 256` with (16 q, 2 kv) or (24, 4) heads (`cascade_dpas_shape_ok`, `attention_qwen.rs`); TQ-paged decode only (16, 2, 256) with `chunk_num <= 64` (`qwen/batched_decode.rs`); fused Q-norm+RoPE needs `head_dim == 256 && n_rot == 64` (`attention_qwen.rs`); HD=256 prefill SDP kernel only. Other shapes drop to slower per-session paths or error.
- GDN: `s_k == s_v` (single `state_size`, `config.rs`), `n_v_heads` a multiple of `n_qk_heads`, conv kernel default 4.
- MoE fused-M kernels: `n_used == 8` and specific expert counts (256, 192, 144) and quant layouts (`continuous-batching.md` section 3.5); otherwise a per-token loop.
- `ModelConfig.head_dim` is a single global value; Gemma 4 sets it to the SWA value and per-layer values live in `LayerWeights` (`config.rs`); consumers must read the per-layer value.
- Gemma 4 MTP: 30-layer main, layer 28 SWA, layer 29 FA, 4-layer head, hidden 1024 / backbone 2816 from the head GGUF (`state.rs`, `M/mtp_gemma4.rs`).
- DFlash batched draft: 32/8/128 attention shape (`M/drafts/dflash.rs`); DFlash2 target taps exactly 5 layers each < 64 (`dflash2.rs`).
- Page size 64; bf16 KV for batched/cascade; `embed_lookup` dtypes Q4_0/Q8_0/Q4_K.

## 9. Support matrix (from code gates)

"yes" = a code path exists and no gate refuses it; "UNVERIFIED" = no gate found, behavior not exercised by a cited test.

| Family | Batched AR decode | Spec verify (solo) | Batched verify | Vision | Expert offload | Radix reuse | TQ / OSCAR KV | Grammar |
|---|---|---|---|---|---|---|---|---|
| Qwen35Moe | yes, greedy/no-grammar/N>=2, logprobs rows stay in batch (`state.rs`) | yes (MTP `fast_batched_verify_qwen`; DSpark) | yes (`batched_verify_n_sessions_m_qwen`) | yes (`config.rs`) | yes (SSD/stream; `lib.rs`) | yes; DFlash2/DSpark disable it unless `LAIATH_DFLASH2_RADIX` (`state.rs`) | yes (`state.rs`); OSCAR+MTP only with `LAIATH_OSCAR_MTP=1` + fused decode | yes via `decode_step` logits (`state.rs`); not with MTP/DFlash/DSpark |
| Qwen35Dense | yes (same host) | yes (MTP, DSpark, DFlash2) | yes (also DFlash2 N-session) | yes (`config.rs`) | NO: refused at init (`lib.rs`) | yes (DFlash2 radix default on at any --max-concurrent when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md, at 1 served by the N=1 bypass itself; see dflash-speculative-decoding.md) | same code path as Qwen35Moe; TQ/cascade kernels validated for (16,2,256) / (24,4,256) only; UNVERIFIED for TQ at 24/4 | yes (same) |
| Gemma4 | yes, greedy only; `want_logprobs` rows run solo (`state.rs`) | yes with `gemma4_mtp` head (`verify_seq_gemma4`) | yes (`batched_verify_n_sessions_m_gemma4`, scheduler path at `max_concurrent >= 2`) | NO (`config.rs`; `state.rs`; prefill bails) | yes at `max_concurrent == 1`; refused at `>= 2` (`lib.rs`) | yes, SWA reuse needs a window source else cold prefill (`state.rs`) | NO: forward requires the bf16 paged backing (`gemma4/decode.rs`) and TQ/OSCAR modes skip allocating it (`lib.rs`); no explicit init refusal found | logits path works through `decode_step_gemma4`; no arch gate found (UNVERIFIED end to end); sparse LM-head gather is Qwen-only; tools rejected by API (`supports_tools` false) |

Other spec/feature gates: DropKV not admitted for Gemma 4 (section 6.4); `max_concurrent` is clamped to 1 under DSpark (`config.rs`).

## 10. Config surface and observability (forward-level)

Env switches read inside forwards: `LAIATH_SKIP_LM_HEAD` (prefill_from_pos tail, `qwen/prefill.rs`; set only by `laiath-bench/src/int4_pure.rs`), `LAIATH_GEMMA4_PREFILL_M_BUCKET` (default on), `LAIATH_GEMMA4_FULLSEQ_MOE` (default off), `LAIATH_GEMMA4_BATCHED_OPROJ` (default on, batched decode o_proj), `LAIATH_GEMMA4_MTP_K`, `LAIATH_BATCHED_MOE_FUSED_M`, `LAIATH_MTP_BATCHED_PREFILL[_MIN_M]`, `LAIATH_PREFILL_CHUNK_SIZE`, `LAIATH_BF16_NORM_DIRECT` (default off; known broken across chunks, `qwen/prefill.rs`).
Trace tags per forward (host trace `FwdScope`): `prefill_with_cache|b=1|m=<seq>` (`qwen/prefill.rs`), `chunk_prefill_fwd|b=1|m=<len>`, `ar_decode|b=1|m=1` (`qwen/decode.rs`), `mtp_verify|b=<n>|m=<m>` (`qwen/verify.rs`).

## 11. Known limits

- Only two forward families exist; every "generic" name (`prefill_with_cache_qwen`, `decode_step_impl_qwen`) is Qwen-first with a Gemma 4 divert.
- `ModelArch::Other` is not refused: an unknown arch loads through the Qwen loader and forward path and is expected to fail or misbehave. UNVERIFIED: what the first concrete failure is for an unknown arch string (no test found).
- `prefill_streaming_qwen`, `forward_qwen`, `forward_gemma4_prefill` and Qwen3 dense (`dense.rs`) have no engine callers.
- Gemma 4 decode ignores `grammar_mask` and returns no logprobs; the Gemma 4 batched decode excludes logprobs rows.
- UNVERIFIED: which `general.architecture` string a MiniCPM-V-4.7 GGUF carries. `ModelArch` has no MiniCPM variant, and the DSpark gate admits only `qwen35`/`qwen35moe` (`config.rs`), so a checkpoint enabled by `163b7bb65` must report one of those.
- `prefill_with_cache_gemma4`, `prefill_from_pos_gemma4` and `prefill_fullseq_moe_gemma4` all return `Err` when `gpu_cache` is `None` (`gemma4/prefill.rs`), so a non-paged path that passes `None` through the dispatch fails for Gemma 4.
- Peer-arch rule gap: the `Arch*` traits are empty, so there is no typed place for a new arch to implement forwards; see the design note in section 3.

## 12. Tests

All paths exist: `laiath-engine-base/tests/{qwen38_config_test,qwen38_load_smoke_test,gemma4_config_test,gemma4_verify_parity,qwen_verify_parity,qwen_verify_m_invariance,mrope_position_oracle_test,gdn_lifecycle_audit_test,gdn_state_pool_test}.rs`; `laiath-core/tests/{prefill_continuation_test,prefill_determinism_test,prefill_determinism_8k_test,gdn_chunk_continuity_matrix_test,cb_batch_n_ud_equiv_test,cb_batch_n_m_verify_paged_equiv_test,cb_batch_n_m_draft_paged_equiv_test,dflash2_draft_batched_equiv_test}.rs`; `laiath-engine/tests/radix_reuse_observability.rs`; `laiath-kernels/tests/{gpu_gdn_batch_n_m_test,gpu_gdn_split_expand_nx_test,gpu_gdn_verify_f32state_test}.rs`; config unit tests in `config.rs` (`dspark_route_table`, `dropkv_qwen35_27b_fa_layout`, `dspark_init_decision_table`).
