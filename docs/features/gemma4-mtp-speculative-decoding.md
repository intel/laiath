---
feature_id: gemma4-mtp-speculative-decoding
feature_name: Gemma 4 MTP Speculative Decoding
spec_id: gemma4-mtp-speculative-decoding
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: Gemma 4 MTP Speculative Decoding

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
Short names: `state.rs` = `laiath-engine/src/state.rs`; `head.rs` = `laiath-engine-base/src/model/mtp_gemma4.rs` (loader);
`draft.rs` = `laiath-engine-base/src/model/drafts/gemma4_mtp.rs`; `verify.rs` = `laiath-engine-base/src/model/forward/gemma4/verify.rs`;
`bdec.rs` = `laiath-engine-base/src/model/forward/gemma4/batched_decode.rs`; `pool.rs` = `laiath-engine-base/src/model/mtp_scratch_pool.rs`;
`lib.rs` = `laiath-engine-base/src/lib.rs`.
The Qwen variant is a separate code path: see `mtp-speculative-decoding.md`.
See also `model-forward-contract.md` for the target forwards (prefill, decode, verify) this feature calls and the state each owns.

## 1. Summary

- Gemma 4 MTP is draft-and-verify speculative decoding with a separate `*-MTP.gguf` head (`general.architecture = gemma4_mtp`): 4 dense transformer layers (3 sliding-window + 1 full-attention), hidden 1024, backbone hidden 2816 (as parsed from the head GGUF; `head.rs`). Draft depth `k` is 1 or 2 (`LAIATH_GEMMA4_MTP_K`, default 2).
- The head has NO KV cache of its own. Its Q projections cross-attend the MAIN model's already-written K/V at layer 28 (last sliding-window layer) for head layers 0-2 and layer 29 (last full-attention layer) for head layer 3 (`draft.rs`, `state.rs`). It reuses the main model's token embedding (default) and has its own tied LM head (`token_embd`, vocab x 1024).
- Each round: draft `k` tokens, run ONE fused main forward over `[prev_token, d_0 .. d_{k-1}]` (M = k+1) via `verify_seq_gemma4`, accept the matching prefix, emit `accepted + 1` tokens. For a greedy request every emitted token is the main model's argmax at its position (`mask_eos=false`), so output equals greedy AR. The standalone driver also serves sampled, logprobs and stop-string requests (section 9).
- Rollback on rejection is a plain `session.pos` reset (no GDN, no draft KV). The uncommitted KV slots beyond `pos` are overwritten by the next round's verify.
- Two drivers: a scheduler path with a per-request pool slot (`max_concurrent >= 2`; draft and verify are batched across sessions) and a standalone single-session inline driver (`run_mtp_speculative_gemma4`), which is what runs at `max_concurrent == 1`.
- Hard-wired to the 30-layer Gemma 4 layout (layer 28 SWA, layer 29 FA); other layouts error at the first MTP request (section 9).

## 2. Scope

| Item | Where |
|---|---|
| Head config parse (`gemma4_mtp.*` KV) | `head.rs` |
| Head weights (48 tensors, Q8_0 + F32 norms, SOA shadows for batched path) | `head.rs` (structs, `load`) |
| Draft step (M=1) | `draft.rs` (`mtp_draft_step_gemma4_soa_with_embed`) |
| Chained-draft projection | `draft.rs` (`mtp_post_projection_host`) |
| Batched N-session draft step | `draft.rs` (`batched_mtp_draft_step_gemma4_n_sessions`) |
| Fused verify (one session / N sessions) | `verify.rs` (`verify_seq_gemma4`), `verify.rs` (`batched_verify_n_sessions_m_gemma4`), `bdec.rs` (`batched_verify_n_m_gemma4`) |
| Scheduler path | `state.rs` (`seed_gemma4_mtp_slot`, the draft and batched-draft calls, the verify call, `gemma4_verify_round_m`) |
| Standalone driver | `state.rs` (`run_mtp_speculative_gemma4`) |
| Pools / scratch | `pool.rs` (`MtpScratchPoolGemma4`), `lib.rs` (single scratch), `lib.rs` (pool) |

## 3. Mechanism

### 3.1 Head loading

- Loaded only from an explicit `--mtp-gguf` or the sibling `<stem>-MTP.gguf` (`laiath-api.rs:mtp_gguf`); the engine probes the file's architecture and routes `gemma4_mtp` to `MtpHeadWeightsGemma4Soa::load` (`lib.rs`). There is no embedded-head fallback for Gemma 4 (`lib.rs` comment; the `RNone` arm loads a Qwen-shaped head only). A load error prints `[mtp_gemma4] load failed: ...; running without MTP`. `--no-mtp` disables it.
- `load` checks `general.architecture == gemma4_mtp`, parses the config, requires every matvec weight to be Q8_0 (dtype 8) and the norms/scalars F32 (`head.rs:load_q8_packed`, `load_f32_norm`), checks `pre_projection` is `hidden x 2*backbone` and `post_projection` is `backbone x hidden`, and logs `[mtp_gemma4] Loading from <path> (N tensors, L layers, hidden=, backbone=, vocab=)` (`head.rs`). Tensor set: 4 globals (`token_embd`, `output_norm`, `pre_projection`, `post_projection`) + 11 per layer (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, `attn_q_norm`, `layer_scalar`, `attn_q`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`); no K/V projections, no k-norm.
- SOA copies of the 5 per-layer matvec weights and of `token_embd`, `pre_projection`, `post_projection` are built at load for the batched path; the AOS copies stay authoritative for the single-session path.
- Engine init: `mtp_mode = MtpOperatingMode::select(has_mtp = Qwen head OR Gemma head, ...)` (`lib.rs`). `mtp_gemma4_scratch` (single, `Mutex`) is always allocated with the head (`lib.rs`); `mtp_gemma4_pool` only when `pool_size >= 2` (`lib.rs`). Pool or scratch allocation failure logs a warning and falls back (standalone driver / AR).
- Draft head, `DFlash2`, `DSpark` exclusivity: DFlash2 and DSpark are refused together with any MTP head at init (`lib.rs`).
- KV budget: the per-block KV bytes are doubled whenever any MTP head is loaded (`mtp_mul = 2`, `lib.rs`), although a Gemma 4 head allocates no MTP KV pool (`n_mtp_layers` counts only the Qwen head, `lib.rs`). UNVERIFIED whether the doubling is intended for Gemma 4.

### 3.2 Draft step (`mtp_draft_step_gemma4_soa_with_embed`, `draft.rs`)

Inputs: `prev_hidden` (backbone width 2816), `prev_token`, `draft_pos`, `kv_seq_k`.

1. Embed `prev_token`. Default `MainEmbed`: a host lookup in the MAIN model's `token_embd_cpu` (any dtype), scaled by `sqrt(2816)`. `LAIATH_GEMMA4_MTP_USE_MAIN_EMBED=0` selects `MtpTied` (the head's own Q8_0 embedding, scaled by `sqrt(1024)`, zero-padded to 2816) (`draft.rs`, `state.rs`).
2. `concat = [embed(2816) || prev_hidden(2816)]` (embedding first, `draft.rs`), `pre_projection` (Q8_0 matvec, 5632 -> 1024) into `hidden`.
3. For each of the 4 layers: `attn_norm`, Q projection (SWA 16x256, FA 16x512), per-head q-norm, RoPE on Q only (SWA: full rotation, theta `theta_swa`; FA: proportional rotation, theta `theta_fa`, `n_rot = head_dim * partial_fa`), SDP cross-attention against the main model's K/V (`fa_decode_sdp_with_paging`; K/V are already RoPE'd and normed by the main model; each sliding-window-kind head layer reads main layer 28's pool with the sliding window, the full-attention-kind head layer reads main layer 29's pool, selected by `layer.kind`, `draft.rs`), output projection, `post_attention_norm`, residual, `ffn_norm`, gate/up, GeGLU, down, `post_ffw_norm`, residual, `layer_scalar` (`draft.rs`).
4. `output_norm`, LM head = `token_embd` matvec over the full vocab, logit softcap with the constant 30.0 (applied unconditionally, `draft.rs`), device argmax with no EOS masking, D2H of the token (`draft.rs`). The post-`output_norm` hidden (1024) is returned for chaining.
- Cross-attention K-slab length: `kv_seq_k = prev_pos.max(1)` — the head reads main positions `[0, prev_pos)`, because the seed token's own main K/V is deferred (written by the next verify). The SDP kernel's query position is `kv_seq_k - 1` while RoPE uses the true `draft_pos` (`draft.rs`, `state.rs`).
- `k = 2` chaining: `post_projection(d_0_hidden)` (1024 -> 2816, `mtp_post_projection_host`) becomes `prev_hidden` of draft 1, whose token is `d_0` and whose `draft_pos = prev_pos + 1`, with the same frozen `kv_seq_k` (`state.rs`). `spec_k` values other than 1 collapse to 2 (`state.rs`).

### 3.3 Verify (`verify_seq_gemma4`, `verify.rs`)

- `verify_tokens = [prev_token] ++ draft_tokens` at positions `[prev_pos, prev_pos + M)`; asserts `session.pos == start_pos` and `start_pos > 0` (callers set `session.pos = prev_pos` first, `state.rs`).
- One paged forward with `seq_q = M` through `gemma4_layer_paged` (same layer call as `prefill_from_pos_gemma4`), final norm over M rows, LM head over all M rows, softcap (`g4.final_logit_softcap > 0`), per-row argmax with `mask_eos` (callers pass false), per-row post-`output_norm` hidden returned (`verify.rs`). `session.pos = start_pos + M` on return.
- Seed K/V write: `skip_seed_kv_write = first_round` (`state.rs`; scheduler `first_verify`, `state.rs`). On round 0 the seed is the last prompt token whose K/V prefill already wrote; the seq_q = M write is not bit-identical to prefill's, so round 0 does not rewrite it (`attention_gemma4_decode.rs` `skip_first_row_kv_write`). Rounds >= 1: the seed is the previous bonus whose K/V was deferred, and verify row 0 installs it. (The doc comments at `state.rs` still say the round-0 write is "idempotent"; the code skips it.)
- Accept (identical to Qwen): prefix of `verify_ids[j] == draft_tokens[j]`, first mismatch or the last row supplies the bonus; `n_committed = accepted + 1` (`state.rs`).
- Commit: `session.pos = verify_start_pos + n_committed` (`state.rs`). Emit accepted drafts then bonus, checking stop after each emit: `is_eos(t)` is `t == eos || t == 1 || t == 106` (unless `LAIATH_EOS_MASK_MIN_TOKENS > 64`), or `emitted >= max_new_tokens` (`state.rs`).
- Carry: `prev_token = bonus`, `prev_hidden = verify hidden at the bonus row` (always post-`output_norm`), `prev_pos = session.pos` (`state.rs`). The bonus passes through `take_forced_think_close` on the scheduler path (thinking-budget injection point, `state.rs`).
- N sessions (`batched_verify_n_sessions_m_gemma4`, `verify.rs`): all sessions must have the same M. `M == 1` delegates to `batched_decode_n_sessions_gemma4`; `M > 1` runs `batched_verify_n_m_gemma4` (weight-bound stages at `N*M` rows, attention per session at `seq_q = M`; details in `continuous-batching.md` section 3.4). Per-session `skip_seed_kv_write` flags are passed through.

### 3.4 Scheduler path (`max_concurrent >= 2`)

1. Admission (`handle_open`, `state.rs`): requires a Gemma head, `LAIATH_MTP_SCHEDULER != 0`, no grammar, no `engine.disable_mtp`, not OSCAR KV, and `mtp_gemma4_pool.acquire()` returning a slot (the pool exists only at `pool_size >= 2`).
2. After main prefill, `seed_gemma4_mtp_slot` (`state.rs`) builds the session's cross-attention side channel, creates `Gemma4MtpSlotState {prev_token = last prompt token, prev_hidden = last-token hidden from prefill, prev_pos = prompt_len - 1, spec_k, first_verify = true, ...}` and moves the scheduler straight to `ReadyToDraft`. There is no MTP prefill (the head has no KV).
3. Driver tick (`state.rs`): `step_spec_verify_gemma4` for `ReadyToVerify` slots, then `step_spec_draft_gemma4` for `ReadyToDraft` slots. Draft and verify are NOT chained in one tick (unlike the Qwen arm): drafts are verified next tick.
4. Draft: with >= 2 eligible slots and equal `spec_k` -> `step_spec_draft_gemma4_batched` (one `batched_mtp_draft_step_gemma4_n_sessions` per draft round; every Q8_0 weight matvec runs once at m = N, the cross-attention SDP and the embedding gather are per session; `draft.rs`); otherwise per session.
5. Verify: `gemma4_verify_round_m` (`state.rs`): grows each session's block table, then `batched_verify_n_sessions_m_gemma4` for N >= 2 (any error ends all N requests, `state.rs`), else per-session `verify_seq_gemma4`.
6. `finalize` releases the pool slot on every terminal path (`state.rs`).

### 3.5 Standalone driver (`max_concurrent == 1`, or no pool slot)

`run_mtp_speculative_gemma4` (`state.rs`) runs the whole request inline on the driver thread: radix prefix match and `from_radix_hit` for a reusable prefix (SWA window restore; abort back to cold on failure), chunked prefill with `prefill_with_cache_gemma4` / `prefill_from_pos_gemma4`, then the same draft / verify / accept loop as above with `prev_hidden` from the prefill's last-row hidden and `prev_pos = prompt_len - 1` (`state.rs`). On success with no radix hit and `completion_tokens > 0` it inserts a PROMPT-prefix entry (`mtp_filled: false`, `inc_ref` once per block id, FA-class block table only) (`state.rs`). Cancel is polled between rounds (`state.rs`); a cancelled request reports `finish_reason = Cancelled`. The module comment at `state.rs` ("radix ... intentionally OMITTED") is stale.

### 3.6 Draft-head prev_hidden source

Prefill / decode capture the main hidden after the final norm by default; `LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM=1` captures the pre-norm hidden instead (`forward/gemma4/decode.rs`, `prefill.rs`). That env affects only prefill/decode captures; the verify path always returns post-norm hidden (`verify.rs`), so with the env set the round-0 seed and later seeds use different semantics. Default is consistent (post-norm everywhere).

## 4. Eligibility and fallback

| Case | Route | Site |
|---|---|---|
| Gemma head loaded, no grammar, no `engine.disable_mtp`, not OSCAR KV, scheduler MTP on, pool slot acquired (needs `max_concurrent >= 2`) | scheduler path | `state.rs` |
| Gemma head and single scratch loaded, no grammar / `disable_mtp` / OSCAR, and NO pool slot (e.g. `max_concurrent == 1`, pool full, pool alloc failed) | standalone inline driver | `state.rs` |
| grammar, `engine.disable_mtp`, OSCAR KV | plain AR | same predicates |
| draft batch: >= 2 eligible `ReadyToDraft` slots with equal `spec_k` | batched draft | `state.rs` |
| verify batch: N >= 2 eligible `ReadyToVerify` slots with a `gpu_cache` | batched verify | `state.rs` |

`LAIATH_MTP_SCHEDULER=0` disables only the scheduler arm (`scheduler_gemma4_mtp_enabled` includes `scheduler_mtp_enabled`, `state.rs`); the standalone arm does not read it, so Gemma MTP still runs inline. UNVERIFIED: whether that is intended.

Code-reading hazard (runtime UNVERIFIED): `handle_open` runs for every submitted request before scheduler admission and the standalone arm has no `pool_size` guard (the Qwen bypass has one). With `max_concurrent = N >= 2`, an (N+1)-th simultaneously open request finds the pool empty and runs the standalone driver inline, blocking the driver thread. The API layer has no `max_concurrent` gate.

## 5. Lifecycle

- Scheduler slot: pool slot acquired at `handle_open`, seeded after main prefill, cycles `ReadyToDraft -> ReadyToVerify -> ReadyToDraft`, released in `finalize`. Cancel is checked at the start of draft and verify steps (`state.rs`).
- Standalone: per-request session and paged cache; scratch is the engine-wide `Mutex` single scratch held for the whole request.
- No MTP-side KV exists, so there is no MTP KV rollback, free or radix co-ownership. The radix entry written by the standalone driver is `mtp_filled: false` with a 1x refcount; an MTP-filled (2x) entry would double-free (`state.rs`).

## 6. Interactions

| Feature | Behavior | Evidence |
|---|---|---|
| Continuous batching | batched draft (equal `spec_k`) and N x M verify at `max_concurrent >= 2`; see `continuous-batching.md` | `state.rs` |
| Radix prefix cache | standalone driver does match + `from_radix_hit` + prompt-prefix insert, with SWA-window restore/capture; scheduler slots use the generic AR prefill/finalize radix path (not traced for MTP specifics: UNVERIFIED) | `state.rs` |
| Grammar / OSCAR KV / `engine.disable_mtp` | MTP off for the request | `state.rs` |
| NVMe offload | Gemma 4 + offload + `max_concurrent >= 2` is refused at init | `lib.rs` |
| DropKV | not admitted: `dropkv_arch_admits` only accepts Qwen35 dense/MoE, and a Gemma MTP head classifies as `SpecPath::Other` | `dropkv_gate.rs` (see `dropkv-kv-eviction.md`) |
| DFlash2 / DSpark | refused together with MTP at init | `lib.rs` |
| Thinking budget | KV-exact forced `</think>` on the scheduler path; stream-only on the standalone driver | `state.rs` |

## 7. Config

| Control | Default | Read at |
|---|---|---|
| `--mtp-gguf <path>` / sibling `<stem>-MTP.gguf` | none, no embedded head | `laiath-api.rs:mtp_gguf`; `lib.rs` |
| `--no-mtp` | off | `laiath-api.rs:no_mtp` |
| `LAIATH_GEMMA4_MTP_K` (1 or 2; anything else is 2) | 2 | `state.rs`. The `--mtp-draft-size` CLI flag is Qwen-only (it sets `LAIATH_MTP_DRAFT_SIZE`) |
| `LAIATH_GEMMA4_MTP_USE_MAIN_EMBED=0` (use the head's tied embedding) | main embedding | `state.rs`; `draft.rs` |
| `LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM=1` | post-norm | `decode.rs`, `prefill.rs` |
| `LAIATH_MTP_SCHEDULER=0`, `LAIATH_MTP_MODE=concurrent\|single` | on, by `max_concurrent` | `state.rs`; `pool.rs` |
| `LAIATH_EOS_MASK_MIN_TOKENS` > 64 (suppress the `eos / 1 / 106` stop; perf harness) | 4 | `state.rs` |
| `LAIATH_DRAFT_PREMISE_LOG` | off | see `continuous-batching.md` section 7 |
| `LAIATH_GEMMA4_MTP_DUMP` (debug dump dir) | off | `draft.rs` |

## 8. Observability

- Response `laiath_metrics.features`: `m5_mtp_drafted`, `m5_mtp_accepted`, `m3_batched_draft_steps`, `m5_cycles`, `m5_draft_ms_total`, `m5_verify_ms_total`, `m3_decode_steps_total` (struct `laiath-api/src/engine.rs`). `m5_mtp_step0/1_survived` are Qwen-only and 0 for Gemma slots (`state.rs`).
- Scheduler slots: drafted = `+1` per draft token (`+2` at k = 2), accepted = accepted drafts (`state.rs`; mapped). `m5_cycles`/`m5_verify_ms_total` are bumped once per verify round (`state.rs`), `m5_draft_ms_total` per draft step.
- Standalone driver sets only `m5_mtp_drafted`, `m5_mtp_accepted`, `m5_cycles` (one per verify round), `prefill_chunk_count`, radix fields and tier codes; the draft/verify ms stay 0 (`state.rs`).
- `m3_batched_draft_steps` is the batching proof field: +1 per slot per batched draft (`state.rs`) and +1 per slot per batched verify with N >= 2; a nonzero value means the request rode a batched dispatch. `m3_batched_decode_steps` is NOT bumped on the Gemma MTP path (only `m3_decode_steps_total`, `state.rs`).
- Log lines: `[mtp_gemma4] Loading from <path> (...)` and `[mtp_gemma4] Arena size ...` at load (`head.rs`); tracing events `run_mtp_speculative_gemma4` (fields `prompt_len`, `max_new_tokens`, `spec_k`, standalone only, `state.rs`), `gemma4_mtp_sched_seeded` (`state.rs`), `gemma4_mtp_radix_reuse_eligible` (`state.rs`), `mtp_gemma4_pool_init` (`lib.rs`). `LAIATH_DRAFT_PREMISE_LOG` `[premise] cb_draft_ticks_total= cb_draft_ticks_ge_2=` is the engine-wide batch occupancy counter (`continuous-batching.md`).
- No Prometheus MTP counters (same as Qwen).

## 9. Limits

- Model layout: `build_mtp_side_channel_gemma4` asserts 30 layers, layer 28 sliding-window and layer 29 full-attention, and needs the bf16 paged backing (`fa_backing`, `fa_block_tables_dev`); anything else fails with an error at the first MTP request (`state.rs`). The head config itself (`num_kv_shared_layers`, layer types) is only parsed, not checked against this hard-coded mapping.
- `k` is 1 or 2 only (chaining is hand-coded for exactly two drafts).
- Batched draft needs equal `spec_k` and `>= 2` slots; batched verify needs equal M (guaranteed by the single `spec_k` knob).
- Draft quality: the draft step reads main K/V only up to `prev_pos` (the seed token enters via embedding + `prev_hidden`), and draft 1 is conditioned on the head's own projected hidden. These affect acceptance only; verification decides every emitted token.
- Gemma 4 N x M verify batches weight-bound stages only; attention is a per-session loop (`continuous-batching.md` 3.4).
- `max_concurrent >= 2` with NVMe offload is refused; the standalone / pool overflow hazard in section 4.
- Sampled, logprobs and stop-string requests are served by the standalone driver when no MTP slot pool exists (`--max-concurrent 1`) and by the scheduler arm when one does (issue 375). A sampled request (temperature > 0) builds its posterior with `laiath-sampling` `sampled_accept` over the verify rows copied to the host after the softcap, and draws the first token from the prefill row the same way; logprobs come from those host rows. Stop tokens and `max_tokens` are cut inside the accepted run, and a stop-string match cancels the request between rounds. Each served request prints `SPEC-DONE req=<id> path=gemma4_mtp finish=<stop|length|cancelled> tokens=<n> drafted=<d> accepted=<a>`, with ` batch=<b>` appended on the scheduler arm; a failed request prints none.
- With a slot pool present and full, a sampled or logprobs request does not fall back to the blocking standalone driver: it runs on AR and the engine prints `SPEC-ROUTE req=<id> path=gemma4_mtp route=ar reason=<sampling|logprobs>` (`speculative-request-kind-routing.md`).
- Acceptance and speedup numbers are workload dependent; no committed artifact is cited here. Measure with `workloads/tests_e2e/test_perf_sweep.py::test_perf_sweep_gemma4_mtp` (`m5_mtp_accepted / m5_mtp_drafted`).

## 10. Tests

Existing files only:
- `laiath-engine-base/tests/gemma4_verify_parity.rs`: `gemma4_verify_parity` (fused seq_q = M verify vs sequential decodes), `gemma4_batched_verify_equiv`, `gemma4_batched_decode_equiv`, `gemma4_nxm_flatten_equiv`, `gemma4_paged_substage_bisect` (all `#[ignore]`, need the GGUF env var + GPU)
- `laiath-engine-base/tests/gemma4_mtp_loader_test.rs` (arch probe, config vs HF, tensor upload), `gemma4_mtp_forward_smoke.rs`, `gemma4_mtp_forward_dump.rs`, `gemma4_mtp_real_prompt_dump.rs`, `gemma4_chunked_repro.rs`
- `workloads/tests_e2e/test_perf_sweep.py::test_perf_sweep_gemma4_mtp`
- No committed test pins the MTP-vs-AR byte-equality end to end; the lossless property rests on the verify/parity tests above plus the accept rule (argmax for a greedy request, the AR sampler for a sampled one).
