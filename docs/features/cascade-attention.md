---
feature_id: cascade-attention
feature_name: Cascade Attention (Shared-Prefix Batched Decode SDP)
status: DONE
last_reviewed: 2026-10-26
type: feature_spec
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Feature: Cascade Attention

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`verify.rs` = `laiath-engine-base/src/model/forward/qwen/verify.rs`;
`batched_decode.rs` = `laiath-engine-base/src/model/forward/qwen/batched_decode.rs`;
`attention_qwen.rs` = `laiath-engine-base/src/model/layers/attention_qwen.rs`;
`mtp_qwen.rs` = `laiath-engine-base/src/model/mtp_qwen.rs`;
`utils.rs` = `laiath-engine-base/src/model/utils.rs`; `cpp` = `laiath-kernels/sycl/sdp_cascade_shared_lgrf.cpp`.

## 1. Summary

- Status: IMPLEMENTED. It is a Full-Attention (FA) SDP optimization for batched Qwen decode. It exists in three places: batched MTP/DFlash2 verify, batched MTP draft, and batched plain AR decode.
- When N >= 2 co-batched sessions have the same leading physical KV blocks (the same block ids in their FA block tables, normally produced by a radix hit), the shared range `[0, S)` is attended ONCE for all N sessions by one DPAS kernel launch (`laiath_esimd_cascade_shared_prefix_sdp_lgrf`). Each session's divergent range `[S, pos+m)` is attended by one N-session-batched causal tail launch (`..._tail_phase1_nsess_lgrf`). A per-session phase-2 launch (`..._phase2_merge_lgrf`) merges the shared and tail partial results with their log-sum-exp statistics.
- The same two-stage kernel family, with no shared stage (`kv_start=0`, `chunk_base=0`), is also the default SDP for every eligible bf16-paged batch, shared prefix or not. In that case "cascade" is just "one batched launch instead of a per-session loop".
- Cascade only touches FA layers. GDN (recurrent) layers are unaffected.
- Only two FA shapes are supported: `head_dim == 256` with (n_q_heads, n_kv_heads) = (16, 2) (Qwen3.6) or (24, 4) (Qwen3.8-27B) (`attention_qwen.rs`). Anything else uses the per-session loop.
- It is not a numerical approximation; the merge is an online-softmax decomposition. It is not a separate feature flag in AR decode (section 5).

## 2. Scope

| Path | Uses cascade? | Entry point | Shared-prefix stage allowed for |
|---|---|---|---|
| Qwen MTP verify and DFlash2 verify (N sessions x M tokens) | Yes | `batched_verify_n_sessions_m_qwen`, FA arm at `verify.rs` | 2 <= N <= 8, 1 <= M <= 4 |
| Qwen MTP draft (N sessions, M = 1) | Yes | `batched_mtp_draft_step_n_sessions` (`mtp_qwen.rs`), cascade block `mtp_qwen.rs`; `shared_len` computed by `step_spec_draft_batched` (`state.rs`) | 2 <= N <= 8 |
| Qwen plain AR decode (N sessions x 1 token, greedy) | Yes | `batched_decode_n_sessions_lp_qwen`, FA arm at `batched_decode.rs` | 2 <= N <= 8 |
| Single-session decode / prefill | No (region-0 scratch only) | | |
| Gemma 4 | No | | |
| TurboQuant-paged (`kv_format` turboquant with `fa_backing_tq`) or OSCAR-paged sessions | No (per-session path) | | |

The non-shared "whole sequence as tail" batched launch is used for any N >= 1 in verify and N >= 1 in AR decode when the batch is `all_bf16_paged` with a supported shape and `cascade_part_regions >= n` (AR) / `>= n` asserted (verify, `verify.rs`).

## 3. Mechanism

### 3.1 Eligibility computation (per FA layer, every call; nothing is cached across rounds)

Verify (`verify.rs`):

1. `cascade_enabled` = env `LAIATH_CASCADE_SDP` is not `"0"` (`verify.rs`).
2. `all_bf16_paged`: for every session `page_size == 64`, `fa_backing` and `fa_block_tables` present, and not TurboQuant-paged for this layer (`verify.rs`).
3. `shared_len`: longest common prefix of the sessions' host block tables for this FA layer (`fa_block_tables[fa_idx]`, entry equality), times 64, capped at the minimum `sessions[i].pos`, floored to a multiple of `CASCADE_CS_SHARED = 1536` (`verify.rs`). It is therefore derived from block-id equality, not from `min(pos)`. Without the floor to 1536 the kernel's `shared_len % 64` and chunk checks cannot hold.
4. `cascade_active` (`verify.rs`) = enabled, 2 <= n <= 8, 1 <= m <= 4, shape ok, `shared_len > 0`, `all_bf16_paged`, plus:
   - the B3 guard `cascade_backings_shared` (`attention_qwen.rs`): every session's `fa_backing.k_mut_ptr(fa_idx)` must be the same pointer (fails closed on any `None` or mismatch). Reason: the shared stage reads session 0's pool for everybody, and a per-session private backing (DFlash2 standalone caches) can have identical block ids over different buffers. Unit tests for the guard: `attention_qwen.rs`.
   - tail fit: `chunk_num_shared + max_i ceil((pos_i + m - shared_len) / 1024) <= MAX_CHUNK_TOTAL (256)` (`verify.rs`).
5. If any condition fails the batch silently takes the non-shared path below, with no error and no log (except the diagnostic line, section 7).

AR decode (`batched_decode.rs`): same structure with `all_bf16_paged` additionally excluding OSCAR-paged sessions, `batched_tail_eligible = all_bf16_paged && shape_ok && buf.cascade_part_regions >= n`, `shared_len` from `cascade_common_block_prefix` (`attention_qwen.rs`, same arithmetic as verify), `cascade_active = batched_tail_eligible && 2 <= n <= 8 && shared_len > 0 && tail fits`. There is NO `LAIATH_CASCADE_SDP` check and NO `cascade_backings_shared` check in this path (grep of `batched_decode.rs` shows the env var only in the diagnostic line). UNVERIFIED: whether AR sessions can ever have distinct backings; the engine-wide shared FA backing is assumed.

Draft (`state.rs`, `mtp_qwen.rs`): `shared_len` is computed from the sessions' host MTP block tables (`mtp_block_table_host`), requires `n >= 2`, `page_size == 64`, and BOTH `LAIATH_CASCADE_SDP != "0"` AND `LAIATH_CASCADE_DRAFT != "0"`; capped at the minimum `draft_start_pos`, floored to `DRAFT_CS_SHARED = 1536`. `cascade_active` in `mtp_qwen.rs` additionally needs 2 <= n <= 8, shape ok, `page_size == 64`, `draft_tail_fits` (shared chunks + max tail chunks of 1024 <= 256), and the same pointer-identity guard on `kv.pool.k_ptr(0)`. The draft reuses the verify cascade's `sdp_part_*` buffers (primary session's `multi_scratch`, via `ensure_cascade_draft_part_ptrs`, `session_cache.rs`); if that fails the whole batched draft is aborted and all sessions are completed (`state.rs`).

### 3.2 Execution when `cascade_active` (verify; AR and draft are structurally the same)

1. Per session, KV is written into its own cache (`verify.rs`; this loop is per session in all three paths).
2. `cascade_shared_prefix_sdp` (`attention_qwen.rs`): one launch for all N sessions over `[0, shared_len)` using session 0's backing pointers and block table; chunk size 1536; writes shared-chunk partials into slots `[0, chunk_num_shared)` of each session's partial region. Rust-side bound check `chunk_num_shared * m * n_heads <= part_session_stride`.
3. `cascade_tail_phase1_nsess_and_merge` (`attention_qwen.rs`): marshals per-session K/V/block-table pointers and `attend_len` into device arrays, one `..._tail_phase1_nsess_lgrf` launch with `kv_start = shared_len`, `chunk_base = chunk_num_shared`, tail chunk size 1024 (`CASCADE_CS_TAIL`, `verify.rs`; `AR_CASCADE_CS_TAIL`, `batched_decode.rs`; `DRAFT_CS_TAIL`, `mtp_qwen.rs`); then one `..._phase2_merge_lgrf` launch per session over `chunk_base + chunk_num_tail` chunks, writing `fa_out`.
4. Output projection follows at M_total rows as in the non-cascade path.

### 3.3 Execution when not `cascade_active` but eligible

- Verify (`verify.rs`) and AR (`batched_decode.rs`): `cascade_tail_phase1_nsess_and_merge` with `kv_start=0, chunk_base=0`. Chunk size ladder from max attend length: <= 4096 -> 128, <= 8192 -> 256, <= 48000 -> 1024, else 2048 if n == 1 and 1536 otherwise.
- Not eligible (unsupported shape, TurboQuant/OSCAR, mixed batch): per-session `fa_decode_sdp_with_paging` loop (`verify.rs`, `batched_decode.rs`). For a supported shape that still falls through, `warn_once_cascade_fallback` logs once per call site (section 7). Eligibility is all-or-nothing per batch because the kernels index sessions densely and share one `part_session_stride`.

### 3.4 Kernel contracts (`cpp`)

- Shared-prefix FFI: head_dim 256 and shape in {(16,2),(24,4)}; `1 <= seq_q <= 8`; `n_sessions >= 2`; `shared_len > 0` and `% 64 == 0`; `page_size == 64`; `chunk_size % 16 == 0`; `chunk_num <= 256`; `chunk_num * seq_q * n_q_heads <= part_session_stride`. Return 1 on any violation or on a combination not in the instantiated table.
- Dispatch table: N = 2..8; (16,2) with QLEN 1..4 and chunk size in {128, 256, 512, 1024, 1536, 2048}; (24,4) with QLEN 1..8 and chunk size 1536 only. So the Rust constants (shared chunk 1536) must match the table; changing `CASCADE_CS_SHARED` for the (24,4) shape requires adding instantiations.
- Tail nsess FFI: `seq_q <= 8`, `n_sessions >= 1`, `chunk_base + max_chunk_num <= 256`, `kv_start % page_size == 0`, part-buffer bound.
- Shared-stage K load uses a 2D transposed-u32 block load and V a 2D-VNNI load; the tail K load uses gather (build-time switches `CASCADE_2D_*`). A prior 2D-VNNI K layout corrupted WL-11-120k8k and was replaced; `LAIATH_CASCADE_SDP=0` is the runtime workaround for a suspected cascade corruption (comment).

## 4. Lifecycle and buffers

- Partial-result buffers `sdp_part_out/max/lse` live in `ScratchBuffers`; the batched (multi-session) instance allocates `n_sessions.min(MAX_CASCADE_N)` regions, each `MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * n_heads (* head_dim)` elements (`scratch.rs`); other instances (prefill, single decode) have one region (`cascade_part_regions`).
- Constants (`utils.rs`): `MAX_CASCADE_N = 16`, `CASCADE_VERIFY_M = 4`, `MAX_CHUNK_TOTAL = 256`. `MAX_CASCADE_N = 16` is a scratch capacity: the shared-prefix stage itself only supports N <= 8 (the `n <= 8` in each `cascade_active`); N in 9..16 degrades to the non-shared batched tail in verify/AR and to the per-session SDP in draft.
- Per-session device pointer arrays (`cascade_tail_k_ptrs` etc.) are `MAX_CASCADE_N` entries long and are copied host-to-device on every FA layer of every call.
- Nothing persists across rounds. Group membership and `shared_len` are recomputed for each FA layer of each call, so joins, leaves, CoW forks and evictions take effect on the next call.

## 5. Interactions and limits

| Topic | Behavior |
|---|---|
| Radix attention | Sessions share a prefix only through equal block ids in their FA block tables, produced by radix hits (`from_radix_hit` fills tables from the entry's `block_refs`, `session_cache.rs`). Two sessions that diverge at block k get `shared_len` at most k*64. |
| MTP / DFlash2 co-batching | `--dflash2-cobatch-width` / `LAIATH_DFLASH2_COBATCH_WIDTH` default `min(max_concurrent, 4)`, hard cap 8, refused with `ConfigUnsupported` above (`lib.rs`), citing the `n <= 8` cascade bound. The verify driver caps eligible N at 16 (`state.rs`). |
| M > 4 (verify) | No shared stage (`m <= 4` in `cascade_active`); the non-shared batched tail launch handles it for supported shapes (tail FFI accepts `seq_q <= 8`). |
| TurboQuant / OSCAR KV | Per-session path; UNVERIFIED for OSCAR in verify (the verify `all_bf16_paged` predicate only excludes TurboQuant, `verify.rs`; the AR predicate excludes both). |
| Long contexts | Shared + tail must fit 256 chunks. At chunk 1536 / 1024 this bounds shared + tail context to roughly 256 chunks; when exceeded the shared stage silently turns off, and `cascade_tail_phase1_nsess_and_merge` returns `Err` if the non-shared route would exceed `part_session_stride` (`attention_qwen.rs`). |
| Failure | Any FFI `rc != 0` returns `Err` from the batched call; the driver falls back to per-session execution (verify: `state.rs`). |
| Not supported | Other head shapes; page size != 64; mixed eligibility in one batch; Gemma 4. |

## 6. Config

| Knob | Read at | Effect |
|---|---|---|
| `LAIATH_CASCADE_SDP` (default on; `"0"` disables) | `verify.rs`, `state.rs` | Disables the shared-prefix stage for verify and draft. The non-shared batched tail still runs. Does NOT affect AR decode. |
| `LAIATH_CASCADE_DRAFT` (default on; `"0"` disables) | `state.rs` | Disables the shared-prefix stage for draft only. Verify is unaffected. |
| `LAIATH_CASCADE_DIAG` (set = on) | `verify.rs`, `batched_decode.rs`, `state.rs` | Diagnostic logging only. |
| `--dflash2-cobatch-width` | `laiath-api/src/bin/laiath-api.rs:dflash2_cobatch_width` | Co-batch width for DFlash2 (see section 5). |

All env knobs are read per FA layer per call (verify, AR) or per draft call, not once at startup. No CLI flag controls cascade itself. The chunk sizes (1536 shared, 1024 tail) are compile-time constants.

## 7. Observability

- `[CASCADE_DIAG] fa_idx=... cascade_enabled=... n= m= shared_len= chunk_num_shared= all_bf16_paged= cascade_active= min_pos=[..]` via `tracing::info!`, first FA layer only, verify (`verify.rs`) and AR (`batched_decode.rs`, which prints `batched_tail_eligible` instead of `cascade_enabled`). Note the field is named `min_pos` but holds every session's pos.
- `[DRAFT_CASCADE] n= cascade_enabled= shared_len= draft_start_pos=[..]` via `eprintln!` (`state.rs`), and `[VERIFY_ROUTE_STANDALONE] ...` via `eprintln!` (`state.rs`), both only with `LAIATH_CASCADE_DIAG`.
- `[LAIATH][cascade-fallback-regression] <site>: ...` via `tracing::warn!`, once per call site, when a supported shape reaches the per-session fallback (`attention_qwen.rs`).
- No Prometheus counters or `/v1/stats` fields exist for cascade. The log markers `cascade_group_formed`, `cascade_fallback_max_n`, `cascade_shared_len_shrink` that an earlier version of this doc listed do not exist in code.

## 8. Tests (all verified to exist)

- `laiath-kernels/tests/cascade_shared_tail_phase1_ult.rs`: kernel ULT for shared-prefix, tail, nsess tail and phase-2 merge on the (16,2) shape against the per-session paged SDP kernel (cossim criterion).
- `laiath-kernels/tests/gqa6_cascade_batch_parity_test.rs`: same for (24,4): nsess tail, shared prefix, N coverage, QLEN x N, `kv_start`, seq_q 5..8.
- `laiath-kernels/tests/gpu_r2r_determinism_test.rs` (cascade/GQA-6 tail cases, e.g. `r2r_gqa6_cascade_tail_nsess_qlen1_n16_no_shared_prefix`), `dflash2_gqa_noncausal_nsess_parity_test.rs`, `esimd_attention_int4_chunked_ult.rs`.
- `laiath-engine-base/src/model/layers/attention_qwen.rs`: `cascade_backings_shared` unit tests.
- `laiath-engine-base/tests/qwen_verify_parity.rs`: verify parity with the shared stage inactive (short independent prompts), so it covers the non-shared batched tail only.
- No Rust-level test checks the shared-stage `shared_len` derivation or `LAIATH_CASCADE_SDP` / `LAIATH_CASCADE_DRAFT` independence (the `cascade_verify_test.rs` and `cascade_env_gate_test.rs` files named in an earlier version of this doc do not exist). End-to-end exposure is via the WL-11 workloads (profile `workloads/ci-profiles/Q4_K_M-RADIX-MTP-WL11-VAR-120K-8K.json`); this doc does not restate their numbers.

## 9. Inkling-2 hd128 GQA-3 shape (S4)

The `inkling2_loop` architecture uses the same shared-prefix idea on a different shape: `head_dim == 128`, 24 query heads, 8 KV heads (GQA 3), with a relative-position bias and an attention sink (`laiath_sdp_cascade_relbias_sink_paged_hd128`, `laiath-kernels/sycl/sdp_cascade_shared_lgrf.cpp`, Rust FFI in `laiath-kernels/src/attention.rs`). It is a separate entry point from the Qwen kernels above; the Qwen shape table in section 3.4 does not apply to it.

- Consumer: `cascade_global_attention` in `laiath-engine-base/src/model/arch/inkling2_loop/batched.rs`, called from the layer-lockstep decode (`decode_step_inkling2_lockstep`, `driver.rs`) on the global applications (8 of the 48 per token). SWA applications never use it.
- Eligibility: 2 to 16 co-batched decode rows, `LAIATH_CASCADE_SDP` on (default; `0`, `off`, `false`, `no` disable it), and at least one leading global block id shared by all rows. The shared prefix is `shared_prefix_blocks`: the longest run of equal block ids across all rows, capped so `prefix * 64` stays inside the shortest row.
- Fallback: kernel return code 1 (nothing launched) runs the solo SDP kernel per row; any other nonzero code is an error.
- Equality: each row's output equals the solo m=1 kernel bitwise, so the knob changes speed only.
- Log: `INKLING2-CASCADE prefix_blocks=<k> n=<N>` when the shared prefix changes.
- Unlike the Qwen AR path (section 3.1), this path does check `LAIATH_CASCADE_SDP`. See feature doc `docs/features/inkling2-concurrency.md`.
