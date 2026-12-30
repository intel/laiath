---
feature_id: dspark-speculative-decoding
feature_name: DSpark Speculative Decoding (Qwen35 GDN-hybrid target, markov + confidence draft heads, single session)
status: DONE
last_reviewed: 2026-10-27
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Feature: DSpark Speculative Decoding

Split out of `dflash-speculative-decoding.md` on 2026-10-27. The text was moved from that doc without a fresh re-read, so check names against the current code. Paths are under `laiath/crates/`.
`dflash.rs (draft)` = `laiath-engine-base/src/model/drafts/dflash.rs`; `dspark.rs` = `laiath-engine-base/src/spec_decode/dspark.rs`;
`weights_dflash.rs` = `laiath-engine-base/src/model/weights_dflash.rs`; `lib.rs` = `laiath-engine-base/src/lib.rs`;
`state.rs` = `laiath-engine/src/state.rs`; `config.rs` = `laiath-engine-base/src/model/config.rs`.
DSpark shares the draft network (`dflash_forward`, context ingest, non-causal attention, `run_proj_quant`) with DFlash1 and DFlash2; that network is described in `dflash-speculative-decoding.md` section 3.1 and is not repeated here. See also `model-forward-contract.md` for the target forwards (prefill, verify) this driver calls.

## 1. Summary

- The draft proposes a block of tokens in ONE parallel forward (anchor token plus mask slots, non-causal cross-attention over target tap hiddens), the target verifies the block in ONE forward, and the longest prefix where `draft_ids[i] == posterior[i]` is accepted plus one bonus token. A greedy request takes `posterior[i]` by argmax; a sampled request draws it with AR's sampler (`sampled_accept`, `laiath-sampling`). Logprobs and stop strings are served (issue 375; `speculative-request-kind-routing.md`).
- Target: production GDN-hybrid Qwen (`ModelArch::Qwen35Dense` or `Qwen35Moe`, `config.rs`). Draft: GGUF `dspark.*` with markov + confidence heads. Enabled by `--dspark-draft`. Single session only; bypasses the scheduler (`state.rs`).
- Differences from DFlash2: draft has markov and confidence heads instead of the grouped causal conv + CandidateSelector; verify width is `chosen_len + 1` (DFlash2 has no `+1`); single engine-global ctx cache pair, so no co-batching.
- No dedicated Prometheus metrics; the only wire-level signal is `RFeatureTrace.m5_*` (section 8).

## 2. Scope

| Target | Draft artifact | Entry | Concurrency | Sampling | Images |
|---|---|---|---|---|---|
| `Qwen35Dense` / `Qwen35Moe` GGUF | `dspark.*` GGUF, or `dspark_config.json` + `dspark.safetensors` (`weights_dflash.rs`) | `run_dspark_speculative_qwen` (`state.rs`) | 1 (`--max-concurrent` clamped, `lib.rs`) | greedy and sampled, with or without logprobs | routed to AR (`dspark_route_eligible`, `config.rs`) |

Refused/not routed to DSpark (falls to AR): grammar requests, the `engine.disable_mtp` per-request flag, images.

## 3. Mechanism

### 3.3 DSpark round (`dspark_generate`, `dspark.rs`)

(Numbered 3.3 to keep the cross-references from `dflash-speculative-decoding.md`.)

Engine side (`run_dspark_speculative_qwen`, `state.rs`): own `Session` + standalone paged `GpuSessionCache`; F32 `thc_gpu[max_ctx, n_extract*hidden]` allocated BEFORE prefill with `max_ctx = prompt_len + max_new_tokens + width`; chunked cold prefill with `set_extract_layers_gpu(taps, thc_gpu, dst_row_start = pos)` around each chunk so tap hiddens land directly on device; first token = prefill argmax (a sampled request draws it from the prefill row with the same sampler); `DSparkGenerateConfig` built with `stop_token_ids = [eos]`.

Round loop (`dspark.rs`):
1. Draft context = target hiddens of positions `0..start-1` (`ctx_len = start`); noise row 0 = embedding of `output_ids[start]` gathered on device (`laiath_dequant_gather_row_q4_0/q8_0/q4_k`); rows `1..block_size` = mask embedding written once at setup. If `mask_token_id >= vocab`, a zero row is used.
2. `dflash_forward(q_len = block_size, ctx_len, reuse_ctx = true)`.
3. All `block_size` draft rows through the target `output.weight` (`quant_matvec_bf16in_kq_m`).
4. Markov chain (when `draft.markov_w1.is_some()`): for step `k < verify_k`, bias = `w2 @ w1[prev_id]` added to row `k`'s logits, argmax on device, `prev_id` of the next step gathered on device; fused pruned argmax `laiath_markov_pruned_argmax` when `rank == 256 && vocab <= 524288 && vocab % 4 == 0` and a `w2_bound` exists. Without markov heads: one batched argmax. Confidence head is only evaluated when `confidence_threshold` is set.
5. Verify width `round_width = chosen_len + 1`, `chosen_len = verify_k` unless a confidence threshold truncates it, never below 1. `fast_batched_verify_qwen` at M = `round_width` with tap capture writing into `thc_gpu[start..]`; `gdn_replay_next_verify` set unless `LAIATH_DSPARK_GDN_REPLAY=0`.
6. Accept/emit as in `dflash-speculative-decoding.md` 3.2; commit with `gpu_cache.commit_gdn_replay(...)` (swap when fully accepted, replay otherwise; falls back to snapshot rollback if the replay is not armed). Rejected tap rows stay in `thc_gpu` but are never read (read bound is `ctx_len`).
7. After the loop `resync_gdn_bf16_shadow()` once.

Tokens are sent to the client per round through one shared emitter; a sampled or logprobs request's entries go with them. Stop ids are checked at each committed position, a client cancel or stop string ends the loop after the round, and `finish_reason` is `cancelled`, `Stop` or `Length` accordingly (`run_dspark_speculative_qwen`, `state.rs`). The engine then prints one `SPEC-DONE ... path=dspark` line.

## 4. Eligibility, init refusals and fallbacks

| Check | Where | Result |
|---|---|---|
| `--dspark-draft` with an MTP head (explicit or auto-detected sibling `-MTP.gguf` / embedded NextN) | `config.rs`, `lib.rs` | init error; pass `--no-mtp` |
| `--dspark-draft` with `--dflash2-draft` | `config.rs`; `lib.rs` | init error |
| target arch not `Qwen35Dense`/`Qwen35Moe` | `config.rs` | init error |
| `block_size + 1 > 16` | `config.rs`, `dspark.rs` | init error, no clamp |
| `LAIATH_DSPARK_VERIFY_K` not an integer, or `> block_size` | `lib.rs`, `config.rs` | init error; 0/unset = `min(5, block_size)` |
| `--max-concurrent > 1` | `lib.rs` | clamped to 1 with a warning |

Routing: DSpark routes iff loaded, no grammar, no `engine.disable_mtp`, no images; otherwise the request runs as plain AR. Sampled and logprobs requests are served: the Qwen DSpark call site passes a neutral temperature and logprobs value to `dspark_route_eligible` (`config.rs`), whose temperature and logprobs terms the Inkling2 route still uses.

## 5. Lifecycle and memory

- Draft weights: loaded once at engine init (`lib.rs`); BF16 projections `k_proj`, `v_proj`, `down_proj`, `fc` stay BF16, `q/o/gate/up` are re-quantised to Q8_0 SOA unless `LAIATH_DSPARK_DRAFT_Q8=0` (`weights_dflash.rs`).
- `target_layer_ids` = `dspark.target_layer_ids` as stored.
- One engine-global `(DFlashCtxCache, DFlashRoundScratch)` pair (`lib.rs`), which is why DSpark is single-session; `dspark.rs` calls `invalidate_ctx_cache()` once per request.
- DSpark skips the engine-wide `shared_fa_kv_backing` and `gdn_state_pool` allocation (`lib.rs`), and every request on such an engine has radix disabled (`state.rs`).

## 6. Interactions

| Other feature | Behaviour | Evidence |
|---|---|---|
| MTP (Qwen / Gemma 4) | mutually exclusive at init | `lib.rs` |
| DFlash2 | mutually exclusive at init | `config.rs` |
| Continuous batching | none (single session) | section 5 |
| Radix prefix cache | always off | `state.rs` |
| DropKV | not supported: DSpark classifies as `SpecPath::Other`, which `dropkv_arch_admits` refuses for every arch | `dropkv_gate.rs`; `dropkv-kv-eviction.md` |
| Vision | images routed to AR | `config.rs` |
| Grammar | not combined; request runs on AR | `state.rs` |
| Thinking / tool parsing | the bypass emits raw decoded token text as `Content` events | `state.rs` |

## 7. Config surface

| Knob | Default | Read at |
|---|---|---|
| `--dspark-draft <dir-or-gguf>` / `--no-dspark` (`--no-dspark` wins) | unset | `laiath-api.rs:dspark_draft |
| `--dspark-block-size N` -> `LAIATH_DSPARK_BLOCK_SIZE` | CLI default 3 (verify width 4); `0` = draft's own `block_size` | `laiath-api.rs:dspark_block_size`; `lib.rs` |
| `--dspark-verify-k K` -> `LAIATH_DSPARK_VERIFY_K` | 0 = `min(5, block_size)` | `laiath-api.rs:dspark_verify_k`; `lib.rs`; `config.rs` |
| `--dspark-confidence-threshold T` -> `LAIATH_DSPARK_CONFIDENCE_THRESHOLD` | unset (no truncation) | `laiath-api.rs:dspark_confidence_threshold`; `lib.rs` |
| `LAIATH_DSPARK_DRAFT_Q8` | on; `0` disables | `weights_dflash.rs` |
| `LAIATH_DSPARK_GDN_REPLAY` | on; `0` disables | `dspark.rs` |
| `LAIATH_DSPARK_GQA_NATIVE` | on; `0` disables the `head_dim == 256` native attention (shared draft-attention path) | `dflash.rs (draft)` |
| `LAIATH_PREFILL_CHUNK_SIZE` | per-arch default; sets the ctx-ingest slab | `lib.rs` |
| `LAIATH_DSPARK_HEAD_DUMP[_ROUNDS]` | off (diagnostic; extra D2H and syncs) | `dspark.rs` |

ABI field: `dspark_draft_path` (`laiath-engine-abi/src/lib.rs`).

## 8. Observability

- `RFeatureTrace` (surfaced as `laiath_metrics.features` by `laiath-api/src/engine.rs`): DSpark sets `m5_cycles = rounds`, `m5_mtp_drafted = sum(chosen_widths - 1)`, `m5_mtp_accepted = sum(acceptance_lengths) - rounds`, `prefill_chunk_count` (`state.rs`). `mean_accept_len = (m5_mtp_accepted + m5_cycles) / m5_cycles`.
- stderr markers (`eprintln!`): `[dspark] init:` (`lib.rs`), `verify_k=`, `start:`, `round N: markov chain took`, `round N: accept=`, `done:`, `request done:` (`dspark.rs`; `state.rs`).
- tracing event `dflash2_dspark_pool_skip` (`lib.rs`) is shared with DFlash2. Which tracing events reach a log sink from inside the engine cdylib is UNVERIFIED.
- No `/v1/metrics` counters specific to DSpark exist.

## 9. Limits

- Acceptance is exact equality of draft and target token (argmax for greedy, AR's sampler for sampled requests); there is no probability-ratio rejection sampling.
- Single session; grammar, `engine.disable_mtp` and image requests fall to AR.
- Multi-slab ctx ingest is not bit-exact versus a single slab (kernel-arm flip below M = 64 mitigated by tail rebalance); acceptance is an accept-rate property only because verification is exact (`dflash.rs (draft)`).
- Measured throughput / accept-length numbers are NOT recorded here. The perf profile that exercises this path is `workloads/ci-profiles/Q4_K_M-PERF-MINICPM-V47-35B-A3B-DSPARK.json`; its `_comment` numbers have no stated commit or date, so they are not repeated.

### 9.1 minicpm5 (MiniCPM5-15B-A2.5B)

Measured speed-up and accept rates are not recorded here (not measured yet).

- Arch gate: `dspark_init_decision` (`config.rs`) admits `ModelArch::MiniCpm5` beside `qwen35` and `qwen35moe`.
- Taps: the driver captures target layers 1,7,13,19,25 (five taps, fc input 10240); draft block size 7 (draft `dspark.block_size`), mask id 5.
- Width: width 8 is `--dspark-block-size 7 --dspark-verify-k 7`; the CLI default block size 3 gives width 4. Also pass `--dspark-draft <draft gguf>` and `--max-concurrent 1`, without `--no-mtp`.
- Draft GGUF conversion (run once; the converter writes all draft tensors including the markov and confidence heads):
  `PYTHONUTF8=1 python skills/pipeline/scripts/convert_dspark_safetensors_to_gguf.py "<draft dir>/model.safetensors" "<draft dir>/config.json" "<out dir>/MiniCPM5-15B-A2.5B-1113-DSpark-bf16.gguf" MiniCPM5-15B-A2.5B-DSpark`
- Route rules: grammar and tool requests, `disable_mtp` and images go to AR. Sampled (`temperature > 0`) and logprobs requests are served on the DSpark path (issue 375); this has not been run on this model. `dspark_route_eligible` keeps its temperature and logprobs arguments for the Inkling2 route.
- Streaming: tokens are emitted per round through one shared emitter (reasoning/content split, UTF-8 buffering) rather than after the loop; a client cancel or stop string ends the loop after the round. Stop ids (the shared `is_stop_token` or `is_eos_like` set) are checked at each committed position.
- Log line: `[dspark] request done: ... width=<w> accept_mean=<f>`, where accept_mean is the mean accepted draft tokens per round, bonus excluded. The perf drivers read it.
- Verify numerics: the minicpm5 verify path must be m-invariant (each row of an M-row verify equals the M=1 decode arithmetic). Not measured at the time of writing.

## 10. Tests (all verified to exist)

- No-GPU unit tests: `laiath-engine-base/src/model/config.rs` `dspark_init_decision_table`, `dspark_route_table`; `weights_dflash.rs` `markov_w2_bound_matches_naive`, `target_layer_ids_*`, `resolve_rope_dim_table`.
- GPU / model-gated: `laiath-core/tests/dspark_oracle_forward_test.rs` (`DSPARK_MODEL_DIR`/`DSPARK_ORACLE_DIR`; also ctx-cache bit-exactness, rebase and ingest-chunking tests; returns early when the env var is missing, so a green run without it is not evidence).
- Kernels (shared draft attention): `laiath-kernels/tests/gpu_gqa_nc_native_parity_test.rs`, `gpu_attention_noncausal_test.rs`, `gpu_rope_asymmetric_test.rs`.
- Python e2e (`workloads/tests_e2e/`): `test_dspark_equality.py` (AR vs DSpark greedy equality, near-tie protocol), `test_perf_sweep.py::test_perf_sweep_minicpm_v47_dspark`. These are validation cases, not regression guards (section 11).

## 11. Regression guards

Guards are `cargo test` ULTs only (see `docs/harness/feature-regression-guard-design.md`); the Python e2e cases above belong to the task validation testset. All five were run on 2026-10-27 at `55ebe6c05` and passed (G/E recipe: `hierarchical-kv.md` section 7: oneAPI on `PATH`, `LAIATH_TEST_GPU=1`, `--offline --features sycl`, `-- --test-threads=1`).

| ID | Invariant | Guard (run from `laiath/`) | Tier | Run |
|---|---|---|---|---|
| DS-I1 | init decision table (10 rows): MTP and DFlash2 conflicts, arch (Gemma4/Other refused), `block_size + 1 <= 16`, Qwen35Dense/Moe accepted at `max_concurrent` 1/2/4 | `cargo test -p laiath-engine-base --lib dspark_init_decision_table` | L | passed |
| DS-I2 | `dspark_route_eligible` table (7 rows): not loaded, grammar, `disable_mtp`, images or `temperature > 0` make it false; the Qwen DSpark call site passes `temperature` 0, the Inkling2 route passes the request's | `cargo test -p laiath-engine-base --lib dspark_route_table` | L | passed |
| DS-I3 | markov pruned-argmax bound equals the naive reference | `cargo test -p laiath-engine-base --lib markov_w2_bound_matches_naive` | L | passed |
| DS-I4 | non-causal GQA native attention and RoPE match reference | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test gpu_gqa_nc_native_parity_test --test gpu_attention_noncausal_test --test gpu_rope_asymmetric_test -- --test-threads=1 --nocapture` | G | passed (2 + 3 + 4), but `gpu_attention_noncausal_test` and `gpu_rope_asymmetric_test` skip their PyTorch-fixture case (`laiath/reference_data_dflash/` is absent), so only the synthetic cases ran |
| DS-I5 | DSpark forward matches the oracle (ctx cache, rebase, ingest chunking) | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-core --test dspark_oracle_forward_test -- --test-threads=1 --nocapture` (the test has no `#[ignore]`; set `DSPARK_MODEL_DIR` / `DSPARK_ORACLE_DIR` if the defaults do not exist, and check the output for a skip) | E | 6 passed (about 3.5 min), no skip line; 5 of 6 fail without `--test-threads=1` |

**Marker status:** tagged `feature="dspark"`: `config.rs` `dspark_*` tests, `weights_dflash.rs` (`markov_w2_bound_matches_naive`, `target_layer_ids_*`, `resolve_rope_dim_table`), `dspark_oracle_forward_test.rs`, and the three shared draft-attention kernel tests (also tagged `dflash2`).

**Run before you push, if you touch:** `dspark.rs`, `weights_dflash.rs`, the DSpark rows of `config.rs`: DS-I1..I3 (L). `dflash.rs (draft)` (shared with DFlash1/DFlash2): DS-I4, plus the DFlash2 guards in `dflash-speculative-decoding.md`. `state.rs` / `lib.rs` init and admission: DS-I1, DS-I2.

**Request kinds (issue 375):** DSpark serves sampled, logprobs and stop-string requests; `config.rs` `dspark_kind_reason_table` pins the shared decision function (`speculative-request-kind-routing.md`).

**Known unguarded:** no cargo test covers the `state.rs` call site of that decision. DSpark x DropKV refusal (`dropkv_gate.rs`) is covered by the DropKV reject table, not here.
