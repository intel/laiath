---
feature_id: turboquant
feature_name: TurboQuant KV Cache Compression
status: IN_PROGRESS
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: TurboQuant KV Cache Compression

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
`tq.rs` = `laiath-kernels/src/turboquant.rs`; kernels live in `laiath-kernels/sycl/`
(`turboquant_compress.cpp`, `turboquant_decompress.cpp`, `turboquant_paged.cpp`, `turboquant_fp8.cpp`,
`esimd_attention_turboquant_decode_paged_v2_lgrf.cpp`); `session_cache.rs` = `laiath-engine-base/src/model/session_cache.rs`;
`decode.rs` / `prefill.rs` / `verify.rs` / `batched_decode.rs` = `laiath-engine-base/src/model/forward/qwen/*.rs`.

## 1. Summary

Status: IN_PROGRESS (partial). The compression and read paths are implemented and wired for the Qwen hybrid models; several
shape and combination limits are hard errors rather than fallbacks (section 4).

- TurboQuant (TQ) stores the KV of full-attention (FA) layers as packed integers instead of bf16. It is opt-in by
  `--kv-cache-dtype turboquant_k3v4` or `turboquant_k8v4` (env `LAIATH_KV_FORMAT`); the default is `bf16`
  (`laiath-cache/src/lib.rs`). Unknown strings silently map to bf16.
- Two presets share everything except the key encoding. Values are always 4-bit per-vector uniform (min/max affine).
  k3v4 keys: Walsh-Hadamard rotation, per-vector RMS rescale, 3-bit nearest-centroid. k8v4 keys: Walsh-Hadamard rotation,
  per-vector max-abs scale, saturating FP8 E4M3.
- There is no QJL stage and no norm-correction stage in the code. Only `head_dim == 256` is supported
  (`session_cache.rs`, `shared_kv_backing.rs`, every kernel hard-codes 256).
- Prefill and decode write compressed rows into a paged packed pool (`SharedKvBackingTq`). k3v4 decode and verify read
  through a fused-dequant SDP kernel that is shape-locked to `n_heads == 16, n_kv == 2` (Qwen3.6-35B-A3B FA shape);
  k8v4 reads by decompressing the whole history into a bf16 scratch and running the normal bf16 SDP.
- GDN (linear-attention) layers are not touched. Qwen only: Gemma 4 prefill requires the bf16 paged backing
  (`gemma4/prefill.rs`).

## 2. Scope

| Item | Value | Evidence |
|---|---|---|
| Presets | `turboquant_k3v4`, `turboquant_k8v4` | `laiath-cache/src/lib.rs` |
| Layers | FA layers, except indices in `LAIATH_TQ_SKIP_LAYERS` | `decode.rs`, `prefill.rs` |
| Head dim | 256 only | above |
| Storage per (token, KV head), head_dim 256 | k3v4: 96 B keys + 128 B values + 2 B K scale + 4 B V (scale, zero) = 230 B; k8v4: 256 + 128 + 2 + 4 = 390 B; bf16 K+V = 1024 B | `session_cache.rs`, `shared_kv_backing.rs` |
| Pool | `SharedKvBackingTq`: per FA layer `k`, `v`, `k_scale`, `v_scale`, indexed through the same block tables and block count as the bf16 pool | `shared_kv_backing.rs` |
| Models | Qwen35 family (dense and MoE). Fused read needs 16/2/256 heads, so Qwen3.6-35B-A3B only for k3v4 (section 4) | `decode.rs` |

## 3. Mechanism

### 3.1 Compression (per `(KV head, position)` vector, one work-group of 256 work-items)

Keys, k3v4 (`turboquant_compress.cpp`, paged variant `turboquant_paged.cpp`): load the f32 vector, 8-stage
Walsh-Hadamard butterfly, multiply by `1/16`, compute the vector RMS, `scale = rms / (1/16)` (stored as fp16, one per
vector; zero when RMS is 0), divide, then quantise to 3 bits against the seven hard-coded Lloyd-Max boundaries for
`N(0, 1/256)` (`turboquant_compress.cpp`), pack 256 x 3 bits into 96 bytes. The per-vector rescale exists because
LAIATH's post-RMSNorm/RoPE keys have per-element sigma far above the centroid design point (file header,
`turboquant_compress.cpp`).

Keys, k8v4 (`turboquant_fp8.cpp`): same butterfly and `1/16`, then `scale = maxabs / 448` over the ROTATED vector
(fp16), `byte = saturating E4M3(rotated / scale)`; 256 bytes per vector. The file header (`turboquant_fp8.cpp`, and
`laiath-cache/src/lib.rs`) says "no Hadamard rotation"; that text is stale, the kernel rotates.

Values, both presets (`turboquant_compress.cpp`): per-vector `vmin`/`vmax`, `scale = (vmax - vmin) / 15`,
`idx = round((v - vmin) / scale)`, two indices per byte (128 bytes); stored fp16 pair `(scale, vmin)`.

Decompression: k3v4 keys are `centroid[idx] * scale`, then the same butterfly and `1/16` (self-inverse), written as bf16;
the eight centroids are the device table uploaded in `enable_turboquant` (`session_cache.rs`). k8v4 keys:
`e4m3_to_f32(byte) * scale`, inverse butterfly. Values: `idx * scale + zero`.

FFI wrappers live in `tq.rs`; flat (non-paged) and paged variants exist for compress and decompress, K and V separately,
for k3v4 and FP8 (`tq.rs` raw block; FP8 symbols `laiath_turboquant_{compress,decompress}_keys_fp8[_paged]`).

### 3.2 Enable and allocation

- Engine init: `LAIATH_KV_FORMAT` is parsed; if TQ, the bf16 FA backing is NOT allocated unless `LAIATH_TQ_SKIP_LAYERS`
  is non-empty, and `SharedKvBackingTq::alloc` is called for the shared FA pool (`laiath-engine-base/src/lib.rs`). On allocation failure it logs `shared_fa_kv_backing_tq_alloc_failed` and continues with no TQ backing
  (the message says "will use bf16", but with no bf16 backing either: UNVERIFIED what happens next).
- The MTP head pool stays bf16 (`lib.rs`); the draft head is not compressed.
- Per session, `enable_turboquant` is called once on three paths: cold paged prefill (`state.rs`), radix-hit
  cache (`state.rs`) and the standalone `generate.rs` paths (`generate.rs`). It sets
  `kv_format`, allocates the per-layer placeholders, the 8-entry centroid table (k3v4 only), a synthetic one-entry block
  table `tq_sdp_block_table` (k8v4 only) and `tq_scratch_bf16` of `2 * max_context * n_kv_heads * head_dim` u16
  (`session_cache.rs`). That scratch is allocated per session for both presets even though k3v4 decode does not
  use it.
- `--tq-min-context N` (`LAIATH_TQ_MIN_CONTEXT`): the session skips `enable_turboquant` when `session.max_context < N`
  (compared with the session's `max_context`, not the prompt length) (`state.rs`). UNVERIFIED: sub-threshold
  sessions then read `fa_backing`, which is not allocated in TQ mode without skip layers (`lib.rs` ignores the
  min-context setting); not exercised.

### 3.3 Prefill

- First (cold) chunk: attention runs on the chunk's fresh bf16 K/V; then every position is compressed one at a time
  (K then V kernel per position, per layer) into the paged TQ pool (`prefill.rs`).
- Later chunks / radix-continuation (`prefill_from_pos`): the chunk's K/V are compressed first (`prefill.rs`),
  then attention reads the history, including this chunk's own rows, from the TQ pool. Default path
  (`LAIATH_TQ_PREFILL_BF16SDP != 0`, `new_len >= 64`): decompress the whole `[0, total_seq_k)` K/V into `tq_scratch_bf16`
  and run one bf16 SDP. For k8v4 this path is forced (`prefill.rs`). With the env set to `0` (k3v4) the
  fused inline-decompress multi-query kernel is used, `chunk_num_v2 <= 64` required (`prefill.rs`).
- So later-chunk prefill attends over quantised keys/values of the current chunk; the cold chunk does not.

### 3.4 Decode (single session, `decode.rs`)

- Write: per FA layer, K and V compress kernels at `pos` (`decode.rs`).
- Read k3v4: `laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf` (fused dequant inside the chunked LGRF SDP; Q is
  Hadamard-rotated once per launch and scores are taken against centroid values directly, the kernel header comment). Chunk
  size by attend length: `<=4096: 128`, `<=8192: 256`, `<=24000: 512`, `<=48000: 1024`, else `2048`
  (`decode.rs`). The read is an Err unless `chunk_num <= 64` and `n_heads == 16 && n_kv == 2 && head_dim == 256`
  (`decode.rs`); there is no bf16-scratch fallback.
- Read k8v4: decompress K (FP8) and V into `tq_scratch_bf16`, then `fa_decode_sdp_with_paging` through the synthetic
  one-block table (`decode.rs`). Works for any shape the bf16 SDP supports with `head_dim == 256`.

### 3.5 Verify (MTP / DFlash2) and batched decode

- Single-session multi-M verify (`verify.rs`) and batched N x M verify (`verify.rs`): k3v4 uses the
  fused kernel with `m` in `[1, 4]`, `chunk_num <= 64`, `16/2/256` heads, else Err; `qhpt` by `m`: `1->2, 2->4, 3->6, 4->4`.
  k8v4: per-session decompress to scratch then bf16 SDP (`verify.rs`), with a once-only log
  warning (`warn_once_cascade_fallback`).
- Batched AR decode, N sessions x 1 token (`batched_decode.rs`): per-session loop; k3v4 fused with the same shape
  check, k8v4 decompress + bf16 SDP.
- Batched and shared-prefix cascade SDP never apply to TQ sessions: the `all_bf16_paged` predicate excludes any
  session with a TQ layer (`batched_decode.rs`, `verify.rs`).
- MTP draft head KV is bf16 and uncompressed.

### 3.6 Radix reuse

Shared radix blocks are packed TQ blocks; scales live in per-block-indexed scale buffers so a hit serves compressed data
without recompression (kernel-level evidence: `laiath-kernels/tests/gpu_turboquant_radix_mtp_integration.rs`). The
partial-tail copy-on-write in `from_radix_hit` (`session_cache.rs`) copies K with stride `n_kv * 96` and V with
stride `n_kv * 64` bytes per position and copies no scale buffers, whereas the allocated layout is 96 (k3v4) or 256
(k8v4) key bytes and 128 value bytes per head plus scales (`shared_kv_backing.rs`). This only runs when the
reuse length is not page-aligned (`tail = reuse_len % page_size > 0`, `session_cache.rs`).
UNVERIFIED whether that case is reachable at runtime for TQ; as written it would mis-address V and miss scales.

## 4. Eligibility and fallback

| Condition | Behaviour | Evidence |
|---|---|---|
| `LAIATH_KV_FORMAT` not k3v4/k8v4 | bf16 (no TQ) | `laiath-cache/src/lib.rs` |
| `head_dim != 256` | `enable_turboquant` / `SharedKvBackingTq::alloc` Err | `session_cache.rs` |
| k3v4 and not (`n_heads == 16 && n_kv == 2`) at decode/verify | Err, no fallback (fails the step) | `decode.rs`, `verify.rs`, `batched_decode.rs` |
| k3v4 and `chunk_num > 64` (long context vs chunk ladder) or verify `m > 4` | Err | same sites |
| layer in `LAIATH_TQ_SKIP_LAYERS` | that layer keeps bf16 and needs a bf16 backing (allocated only because the env is non-empty) | `lib.rs` |
| k8v4 | every read decompresses the full history to scratch; no fused kernel; no cascade | `decode.rs` |
| Gemma 4 | prefill Err without bf16 backing | `gemma4/prefill.rs` |
| DropKV | refused at engine init (`reason=kv-dtype`) | `laiath-engine/src/dropkv_gate.rs` |
| OSCAR | separate format `oscar_int2`, mutually exclusive (one `LAIATH_KV_FORMAT`) | `laiath-cache/src/lib.rs` |

`LAIATH_TQ_SKIP_LAYERS` indices are FA-layer ranks (`fa_idx`), not model layer numbers (`decode.rs`).

## 5. Lifecycle

- Allocation: engine init allocates the shared TQ pool once; each session allocates `tq_scratch_bf16` and, for k8v4,
  `tq_sdp_block_table` (section 3.2).
- Append: each prefill position and each decode/verify token is compressed when written; there is no re-quantisation.
- Free: blocks return to the shared block pool; the packed data and scales are overwritten when a block is reused.
- Block accounting: the pool's block count comes from the same descriptor as the bf16 pool; compression does not enlarge
  the block count, it removes the bf16 backing allocation (`lib.rs`).

## 6. Interactions

| Feature | Interaction |
|---|---|
| radix-attention | shared blocks hold packed data; see 3.6 for the tail-copy caveat |
| MTP / DFlash2 verify | supported with the fused kernel for `m <= 4` (k3v4) or scratch path (k8v4) |
| continuous batching | works per session; batched/cascade SDP is disabled when TQ is on (3.5) |
| DropKV | rejected |
| NVMe offload of KV | UNVERIFIED (not traced) |
| decode byte estimate | `decode_bytes_per_token` returns 0 for non-bf16 KV (`state.rs`) |

## 7. Config

| Control | Default | Read at |
|---|---|---|
| `--kv-cache-dtype {bf16, turboquant_k3v4, turboquant_k8v4}` -> `LAIATH_KV_FORMAT` (explicit env wins) | `bf16` | `laiath-api/src/bin/laiath-api.rs:kv_cache_dtype` |
| `--tq-min-context N` -> `LAIATH_TQ_MIN_CONTEXT` | 0 (always TQ) | `laiath-api.rs:tq_min_context`; `state.rs` |
| `--tq-skip-layers a,b` -> `LAIATH_TQ_SKIP_LAYERS` | empty | `laiath-api.rs:tq_skip_layers`; `lib.rs` |
| `LAIATH_TQ_PREFILL_BF16SDP=0` (k3v4 later-chunk prefill uses the inline-decompress multi-query kernel) | on | `prefill.rs` |
| `LAIATH_TQ_TRACE` (prints the first 32 and then every 100th compress/decompress call) | off | `tq.rs` |
| `LAIATH_TRACE_KERNELS=1` (enables the `_ns` counters) | off | `laiath-kernels/src/trace.rs`; guard `crate::trace::enabled()` in each `tq.rs` wrapper |

CI profiles in `workloads/ci-profiles/`: `Q4_K_M-RADIX-MTP-TQ.json`, `-TQ-PERF.json`, `-TQ-CONCURRENT.json`, `-TQ-WL11.json`
(k3v4) and `Q4_K_M-RADIX-MTP-K8V4-CONCURRENT.json`, `-K8V4-WL11.json` (k8v4), all Qwen3.6-35B-A3B with an external
`--mtp-gguf`.

## 8. Observability

`/v1/metrics` (`laiath-api/src/handlers/metrics.rs`; engine side `laiath-engine/src/lib.rs`, read across the
ABI verb `engine_tq_metrics_snapshot`): `laiath_tq_compress_calls_total`, `laiath_tq_decompress_calls_total`,
`laiath_tq_compress_tokens_total`, `laiath_tq_decompress_tokens_total`, `laiath_tq_compress_ns_total`,
`laiath_tq_decompress_ns_total`, and gauge `laiath_kv_format`.

- The counters are bumped inside the FFI wrappers in `tq.rs` only, i.e. standalone compress and decompress kernel calls.
  The fused SDP kernel (`laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf`) does not bump any counter, so with k3v4
  decode the decompress counters stay near zero apart from prefill's decompress path.
- `compress_tokens` counts positions per call (1 for paged single-position calls); `decompress_tokens` counts
  `end_pos - start_pos`. The `_ns` counters accumulate only under `LAIATH_TRACE_KERNELS=1`.
- `laiath_kv_format` is inferred, not read from config: label `turboquant_k3v4` when `compress_calls > 0`, else `bf16`;
  k8v4 is therefore also labelled `turboquant_k3v4` (`metrics.rs`).
- No `laiath_kv_compression_ratio` metric exists in the code.
- Log events: `shared_fa_kv_backing_tq_alloc_ok` with `bytes` and `shared_fa_kv_backing_tq_alloc_failed` (tracing, `lib.rs`).
  No `[TQ] compress ...` line exists in the code.

## 9. Limits

- `head_dim == 256` only.
- k3v4 read needs `n_heads == 16`, `n_kv == 2`; other Qwen shapes (e.g. a dense model with a different head layout)
  fail at the first decode/verify step with k3v4. k8v4 has no such shape check.
- Verify width `m <= 4` for the fused k3v4 path.
- k3v4 attend length is capped by `chunk_num <= 64` with chunk size 2048 above 48000 keys, i.e. 131072 keys
  (`decode.rs`); longer contexts Err.
- k8v4 decompresses the full history per layer per step (no fused kernel); it trades speed for fidelity and compression
  of 390 B vs 1024 B per head-token.
- Quantisation is lossy. Keys use rotation plus a per-vector scale, values use 4-bit affine; no end-to-end quality bound is
  asserted here. UNVERIFIED: earlier docs quoted cos_sim / PPL numbers from other implementations; none is a measurement of
  this code.
- Memory saving is the bf16 FA backing that is not allocated; the per-session `tq_scratch_bf16` is a fixed
  `2 * max_context * n_kv_heads * head_dim` u16 cost, per session.
- No committed benchmark artifact for TQ speed or accuracy was verified; throughput and capacity figures from earlier
  versions of this document are removed (UNVERIFIED).

## 10. Tests

- `laiath-kernels/tests/gpu_turboquant_paged_sdp_ult.rs` (fused TQ SDP vs decompress + bf16 SDP; several (seq_k, m, qhpt) cells; CS sweeps; GPU)
- `laiath-kernels/tests/gpu_turboquant_radix_mtp_integration.rs` (`tq_paged_shared_block_reuse_fused_sdp`, `tq_paged_shared_block_partial_reuse`, `tq_paged_reversed_block_table_reuse`; GPU)
- `laiath-kernels/tests/gpu_turboquant_fp8_key_ult.rs` (FP8-key flat and paged round trip; GPU)
- `laiath-cache/src/lib.rs` `kv_format_tests` (preset parsing, `is_turboquant`)
- `laiath-model/src/reference/turboquant.rs` (CPU reference used by the ULTs)
