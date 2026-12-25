---
feature_id: qwen3vl-vision-support
feature_name: Qwen3.6-35B-A3B / Qwen3.8 / Qwen4-35B-A3B Vision (Image and Video Input) Support
status: DONE
last_reviewed: 2026-10-26
type: feature_spec
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Feature: Vision (Image Input) for Qwen3.5/3.6/3.8

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
`state.rs` = `laiath-engine/src/state.rs`; `prefill.rs` = `laiath-engine-base/src/model/forward/qwen/prefill.rs`;
`mrope.rs` = `laiath-engine-base/src/model/forward/qwen/mrope.rs`;
`vit_forward.rs` / `vit.rs` / `vit_output_cache.rs` = `laiath-engine-base/src/model/`;
`vision_preprocess.rs` = `laiath-model/src/vision_preprocess.rs`.

Classification: IMPLEMENTED for still images (not video). Not implemented: video, Anthropic `source.type: "file"`, vision on Gemma 4, vision-specific metrics beyond the three counters in section 8.

## 1. Summary

- Images arrive on both HTTP surfaces (OpenAI `image_url`, Anthropic `image` blocks; inline base64/data URI or remote `https` only (`http://` is rejected with 400); Anthropic base64 PDFs are rendered to page images). Each image is carried to the engine as `RContentPartVariant::ImageBytes` in message order.
- Everything image-specific that is not GPU work happens synchronously on the engine driver thread in `handle_open` (`state.rs`): decode, `smart_resize`, bicubic resize, normalize, patchify (`preprocess_image`, `vision_preprocess.rs`), SHA-256 content fingerprint, placeholder expansion, and a full-prompt 3-axis M-RoPE table. There is no ViT cost estimate and no admission deferral for images.
- The vision tower (mmproj GGUF, 27-layer ViT + 2-layer MLP merger) runs on the GPU inside the prefill call, once per image on a cache miss (`vit_forward_one_image`, `vit_forward.rs`). Its merged output rows overwrite the placeholder-token rows of the host embedding buffer before layer 0 (`prefill.rs`). There is no per-layer injection (no DeepStack).
- The LLM sees M-RoPE (3 axes) only through the position table; decode and verify use `pos + mrope_position_delta` on all three axes.
- Radix prefix reuse stays enabled for image requests: the radix KEY (never the real prompt) has the first 4 ids of each image's placeholder run replaced by ids derived from the image's content fingerprint. A cross-request, byte-budgeted host cache of ViT outputs (`VitOutputCache`) skips the ViT forward for a re-sent image.

## 2. Scope

| Piece | Where | Notes |
|---|---|---|
| Request parsing (OpenAI) | `laiath-api/src/protocol/openai/schema.rs` `parse_content_part` | `data:` URI -> `ContentPart::Image`; `http(s)` -> `ContentPart::ImageUrl` (resolved later) |
| Request parsing (Anthropic) | `laiath-api/src/protocol/anthropic/schema.rs` `parse_anthropic_image_block` | `base64` and `url` sources only |
| Remote fetch | `laiath-api/src/image_fetch.rs` `resolve_image_urls`, `resolve_anthropic_image_urls` | called from `openai/handler.rs`, `anthropic/handler.rs` |
| PDF -> pages | `laiath-api/src/pdf_render.rs`, `anthropic/schema.rs` document blocks | Anthropic `document` blocks only; PDFium bound at runtime |
| API -> engine ABI | `laiath-api/src/engine.rs` | `ImageBytes{mime, bytes}`; an unresolved `ImageUrl` is a hard error (`engine.rs`) |
| Preprocess | `vision_preprocess.rs` | `smart_resize`, `preprocess_image`, `preprocess_rgb8` |
| Admission | `state.rs` `handle_open`, `build_chat_messages` | caps, gates, expansion, M-RoPE table |
| ViT weights | `vit.rs` `VitConfig`, `VitWeights::load`; loaded in `laiath-engine-base/src/lib.rs` | from `--mmproj` |
| ViT forward | `vit_forward.rs` | host loop over images; GPU kernels |
| Splice | `prefill.rs` (`prefill_with_cache_qwen`), (`prefill_from_pos_qwen`) | host-side row overwrite |
| M-RoPE | `mrope.rs` (`compute_mrope_position_ids` `image_chunk_intersection` ) | pure host logic |
| ViT output cache | `vit_output_cache.rs`; built at `lib.rs` | |
| Radix key | `state.rs` `radix_key_view`, `hash_image_bytes` | |

Supported archs: `ModelConfig::supports_vision()` = `Qwen35Moe | Qwen35Dense` (`laiath-engine-base/src/model/config.rs`). Gemma 4 is rejected at admission.

## 3. Mechanism

### 3.1 Ingestion (API layer)

- OpenAI: `content` array parts. `image_url.url` starting with `http://`/`https://` becomes `ContentPart::ImageUrl` (the remote fetch then accepts only `https`; `http://` is rejected with 400); otherwise it must be `data:<mime>;base64,<payload>` (`parse_data_url`, `schema.rs`), else a 400. Content part types other than `text`/`image_url` are an error.
- Anthropic: `{"type":"image","source":{"type":"base64","media_type","data"}}` or `{"type":"image","source":{"type":"url","url"}}`; any other `source.type` (including `file`) is a parse error (`anthropic/schema.rs`). `audio`, `image_url` and `input_audio` blocks inside an Anthropic request are unsupported and warn-and-dropped (`is_image_or_audio`, `schema.rs`).
- Anthropic `document` blocks with base64 `application/pdf` are rendered page by page to PNG at 1536 px (`RENDER_TARGET_PX`), up to `MAX_PDF_PAGES = 100` pages, and enter the same image pipeline as `ContentPart::Image`. Because the engine caps images per request (section 4), a PDF of more than 10 pages is rejected at engine admission, not at the API. `url` document sources are fetched via `fetch_remote_document` (Content-Type check differs).
- Remote fetch (`image_fetch.rs`): default-on, no flag. 5 s timeout, 10 MiB body cap, redirects not followed (treated as failure), `Content-Type` must be `image/*` (its value becomes the mime). With no `HTTP(S)_PROXY` for the scheme, DNS is resolved and every address is checked against loopback/link-local/private/unspecified/multicast ranges; when a proxy is configured the IP guard is skipped by design (the proxy is the boundary). Every failure is a 400.
- The OpenAI/Anthropic content is flattened into `RContentPartVariant::{Text, ImageBytes}` in wire order (`engine.rs`). `mime` is passed through but unused by the engine: decoding is by content sniffing (`image::load_from_memory`, `vision_preprocess.rs`).

### 3.2 Admission (driver thread, `handle_open`)

1. `build_chat_messages` (`state.rs`): for each image part, pushes `(bytes, mime)` into `pending_images` and appends the text `<|vision_start|><|image_pad|><|vision_end|>` at that position of the message text (newline-joined with neighbors). An `ImageUrl` part at this point returns an error.
2. Gates, in order (each emits a tracing event and an `InvalidRequest` terminal outcome via `emit_admission_rejection`): more than `MAX_IMAGES_PER_REQUEST = 10` (`state.rs`, event `admission_rejected_too_many_images`); arch without vision (`admission_rejected_image_arch_unsupported`); no `vision_weights` (fires when no `--mmproj` was passed; a bad or rejected `--mmproj` refuses engine init instead, see section 4).
3. The chat template renders the prompt with one `<|image_pad|>` (id `QWEN35_VL_IMAGE_TOKEN_ID = 248056`, `config.rs`) per image. The conversation-token-cache prefix splice is skipped when images are present (`state.rs`). Exactly one contiguous pad run per image is required, else `admission_rejected_image_pad_count`.
4. Per image, in order (`state.rs`): `hash_image_bytes` (`crypto::fingerprint_u128`: SHA-256 fingerprint, first 16 bytes -> `u128`); `preprocess_image` with `VisionPreprocessConfig::default()`; `n_merged = t * (h/2) * (w/2)` (`QWEN35_VL_SPATIAL_MERGE_SIZE = 2`); the single pad token is replaced by `n_merged` copies; a `PendingImageSplice { pixel_values, image_grid_thw, splice_start, splice_len = n_merged, image_hash, cached_embedding: None }` is recorded with the position in the progressively expanded prompt. A preprocess error is `admission_rejected_image_preprocess_failed`.
5. `compute_mrope_position_ids` is run once over the whole expanded prompt (`state.rs`), stored as `session.mrope_positions` (`state.rs`). A run-length/grid mismatch is `admission_rejected_mrope_mismatch`. Text-only requests keep per-chunk flat positions.
6. `radix_persist_len` for image prompts subtracts only the generation-prompt scaffold tail from the expanded length (`state.rs`); for text-only prompts the older `no_gen.len().min(prompt_len)` is kept.

### 3.3 Preprocessing (`vision_preprocess.rs`)

- `VisionPreprocessConfig::default()`: `patch_size 16`, `merge_size 2`, `temporal_patch_size 2`, `min_pixels 65_536`, `max_pixels 16_777_216`, `image_mean = image_std = [0.5; 3]`. These are compile-time constants, not read from the mmproj or from any preprocessor config at runtime. The struct comment still calls `min_pixels`/`max_pixels` "provisional" (comment is stale relative to the doc claim; the values themselves are what the code uses).
- `smart_resize(h, w, factor = 32, min, max)`: round-half-to-even to multiples of 32; if `h_bar*w_bar > max_pixels` scale down with floor, else if `< min_pixels` scale up with ceil. Resulting merged-token count lies in 64 to 16384. It `assert!`s `max/min side <= 200` (see Limits).
- Pipeline: decode to RGB8 -> PIL-exact bicubic resize (hand-written `pil_bicubic_resize`; the `image` crate filters were measured to diverge from PIL) -> `/255`, normalize -> repeat the single frame to `temporal_patch_size = 2` -> reshape/permute to `[grid_t*grid_h*grid_w, 3*2*16*16]` with `grid_t = 1`. Rows are ordered in 2x2 merge-window groups (`gh, gw, mh, mw`), so each merge window is 4 consecutive rows. Returns `(pixel_values, [1, grid_h, grid_w])`.

### 3.4 ViT forward (`vit_forward_one_image`)

Dimensions come from the mmproj GGUF (`VitConfig::from_gguf`, `vit.rs`: block_count, embedding_length, feed_forward_length, head_count, patch_size, spatial_merge_size; `out_hidden_size` from `mm.2.weight`'s shape). Required `p % 4 == 0`. Stages:

- A: patch embed. The two temporal halves of the Conv3D weight are rebuilt host-side into `W[1536, hidden]` on every call (`reconstruct_patch_embed_weight`), oneDNN matmul, row bias.
- B: learned 48x48 position embedding, bilinear 4-tap gather+add on GPU (`laiath_vit_pos_embed_gather_add`, `VIT_POS_GRID`).
- C: per layer: LayerNorm -> QKV -> 2D (height/width) rotary on Q/K -> bidirectional (non-causal) flash attention (`laiath_vit_flash_attn_noncausal`) -> out-proj -> residual -> LayerNorm -> FFN up -> GELU-tanh -> FFN down -> residual. Row dimension is tiled in `VIT_TILE_PATCHES = 4096` rows; K and V are resident full-P bf16 buffers, Q and attention output are tile-local (`vit_layer_forward`, `vit_forward.rs`). Hidden state is f32.
- D: post-LayerNorm, merge groups of 4 rows into `4*hidden`, `mm.0` (bf16 matmul + bias, GELU-erf), `mm.2` (+ bias), tiled in the same 4096-row chunks, copied to host. Output `[p/4, out_hidden_size]` f32.

No DeepStack: the code only produces one output tensor per image; nothing re-injects features at later LLM layers.

### 3.5 Splice and chunk straddling

- Each prefill chunk builds `PendingVitSplice`s via `pending_vits_for_images` (`state.rs`): for every image, `image_chunk_intersection(splice_start, splice_len, chunk_start, chunk_len)` (`mrope.rs`); non-overlapping images are dropped; kept ones carry chunk-relative `splice_start`/`splice_len`, `full_splice_len`, and `embedding_row_offset`.
- `prefill.rs` / : for each splice, use `cached_embedding` if `Some`, else run the ViT forward and push `(image_index, Arc<Vec<f32>>)` to `computed_embeddings`; assert output hidden size and row count; copy rows `[embedding_row_offset, +splice_len)` into `hidden_host` at `splice_start`. This overwrite is before the upload to the GPU buffer, so no layer-level change is needed.
- The caller folds `computed_embeddings` back into `slot.pending_images[idx].cached_embedding` and into `VitOutputCache` (`state.rs`), so a later chunk that touches the same image's tail rows reuses the output instead of re-running the ViT. The MTP bypass consults but never writes the process cache (`state.rs`).
- `mrope_position_delta` is set once in cold chunk 1 from the full table: `delta = (max_axis_value + 1) - full_prompt_len` (`mrope_position_delta_from_full_table`, `mrope.rs`; `prefill.rs`). Later chunks slice the precomputed table (`prefill.rs`).
- Decode, batched decode and batched verify use `pos + mrope_position_delta` (`decode.rs`, `batched_decode.rs`, `verify.rs`). After the image run, text positions are consecutive, so decode is a 1D position shifted by the (usually negative) delta.
- `compute_mrope_position_ids`: text runs advance all three axes together; an image run gets `t = start`, `h = start + row`, `w = start + col` per merged token, then `current_pos += max(grid_h, grid_w) / 2`. Frequency-slot-to-axis mapping is `axis_of_slot` (`mrope.rs`); `mrope_section = [11, 11, 10]` from the GGUF `rope.dimension_sections`, falling back to `QWEN35_VL_MROPE_SECTION` (`config.rs`). Interleaved layout (`QWEN35_VL_MROPE_INTERLEAVED = true`).

### 3.6 ViT output cache (`vit_output_cache.rs`)

- Key: the 128-bit image hash. Value: host `Arc<Vec<f32>>` (or a bf16 shadow). Byte-budgeted LRU with a soft refcount pin: `get_or_reserve` bumps the pin on a hit, `insert` stores with refcount 1, `release` decrements, `evict_to_fit` skips pinned entries. An image larger than the whole budget is never inserted.
- Budget = `LAIATH_VIT_CACHE_IMAGES` (default 8) x `180 * hidden_size * bytes_per_elem` (`lib.rs`); `0` disables (the always-miss shell). Built only when `vision_weights` loaded. Every real consult (the per-request `cached_embedding` empty) logs `vit_cache_lookup{hit}` (`state.rs`).

### 3.7 Radix interaction

- `radix_key_view` (`state.rs`) returns a copy of the prompt in which, for every image, the first `min(splice_len, 4)` ids of its run are replaced with the four u32 words of the image hash OR'd with `1<<31` (`IMAGE_HASH_TOKEN_ID_BASE`). `radix_insert_tokens` (the tree key, `state.rs`) uses this view; the real `prompt_ids` fed to the model is unchanged. Spans are disjoint, so fold order is irrelevant; the substitution is positional, so swapped images key differently.
- Guards: `radix_snap_lands_mid_image_segment` filters out replay snapshot candidates that fall strictly inside a 4-id segment (admission selection and mid-flight re-lookup, e.g. `state.rs`); `reuse_matched_len` is hard-`assert!`ed to be `<= seg_start` or `>= seg_end` (`state.rs`). `radix_hit_would_splice_image_span` is now observability only: it emits `radix_image_guard_fired` with `path = "ar" | "mtp"` (`state.rs`).
- Replay of a window that reaches an image uses real ids (`real_tokens_from_radix_key_view`, `state.rs`, used) plus a freshly built ViT splice for that window, so synthetic ids never reach `embed_lookup` (a `debug_assert!` checks this).

## 4. Eligibility, gates, fallbacks

| Condition | Result | Site |
|---|---|---|
| > 10 images | request rejected (InvalidRequest) | `state.rs` |
| arch is not Qwen3.5/3.6 MoE or Qwen3.8 dense | rejected | `state.rs` |
| no usable mmproj | rejected | `state.rs` |
| mmproj fails to load, arch not vision, `out_hidden_size != hidden_size`, or `spatial_merge_size != 2` | engine init refused (`ConfigUnsupported`; the message names the mmproj path and the cause; non-zero process exit); event `vision_weights_refused` | `lib.rs` (the `vision_weights` match in `EngineState` init, search `vision_weights_refused`) |
| decode failure / bad image bytes | `admission_rejected_image_preprocess_failed` | `state.rs` |
| DSpark loaded + image request | routed to plain AR (`dspark_route_eligible` has a `!has_images` term, marked TEMPORARY) | `config.rs`, `state.rs` |
| legacy blocking MTP bypass (`mtp_mode.pool_size() <= 1`) | runs with images (all N images, any chunking) | `state.rs` |
| DFlash2 N=1 bypass | runs with images (`pending_images` and the M-RoPE table are passed) | `state.rs` |
| Gemma 4 prefill | `bail!("... does not support pending_vits (images)")` | `prefill.rs`, |

Prompt length checks (`max_ctx`) apply after expansion, so an image adds up to 16384 tokens.

## 5. Lifecycle

- Admission-time data (`pixel_values`, grid, hash) lives on the `RequestSlot` for the request's lifetime; the process cache and `Arc` clones outlive it.
- A cancelled or failed request before prefill drops `pending_images`; no GPU state exists yet. The ViT forward allocs are local to the call and dropped after `gpu.sync()`.
- Radix insert at finalize uses the key view, so a following turn that re-sends the same image bytes at the same prompt position hits the same path.

## 6. Interactions

- Chunked prefill: handled by the whole-prompt M-RoPE table and `image_chunk_intersection` (section 3.5). The ViT forward itself is atomic per image and is not chunked; it blocks the driver thread for its duration (it runs inside `run_prefill_chunk`, no yielding between layers).
- MTP: scheduler MTP, legacy MTP bypass and batched verify read the per-session delta (`mtp_buf.mrope_delta`, `generate.rs`; `verify.rs`).
- DropKV: `pos` and `mrope_position_delta` are shifted together so `pos + delta` is unchanged (`laiath-cache/src/dropkv.rs`). Interaction with an image span in the evicted region was not checked (UNVERIFIED).
- Grammar / tool calls: no image-specific restriction in code.

## 7. Config

| Surface | Name | Default | Read at |
|---|---|---|---|
| CLI | `--mmproj <path>` | none (text-only); no sibling auto-detection | `laiath-api/src/bin/laiath-api.rs:mmproj`, ABI `REngineConfig.gguf_mmproj_path` |
| CLI / env | `--vit-cache-images N` / `LAIATH_VIT_CACHE_IMAGES` | 8; `0` off; env wins over the flag | `laiath-api.rs:vit_cache_images`; `lib.rs` |
| CLI / env | `--vit-cache-dtype` (`f32` or `bf16`) / `LAIATH_VIT_CACHE_DTYPE` | `f32` (bit-exact with the miss path); unknown strings fall back to `f32` | `laiath-api.rs:vit_cache_dtype`; `lib.rs` |
| const | `MAX_IMAGES_PER_REQUEST` | 10 | `state.rs` |
| const | remote fetch timeout / body cap | 5 s / 10 MiB | `image_fetch.rs` |
| env (proxy) | `HTTP_PROXY` / `HTTPS_PROXY` | switches off the IP-range SSRF guard | `image_fetch.rs` `proxy_configured_for` |

CI profile that serves vision: `workloads/ci-profiles/Q4_K_M-RADIX-MTP-VIT.json` (`--mtp-gguf ... --mmproj ... --max-concurrent 1 --max-ctx 16384`).

## 8. Observability

Exists:

- tracing events: `vision_weights_loaded`, `vision_weights_refused`, `vit_output_cache_init`, `vit_cache_lookup{hit}`, `radix_image_guard_fired{path}`, `admission_rejected_{too_many_images, image_arch_unsupported, image_pad_count, image_preprocess_failed, mrope_mismatch, image_request}`.
- `/v1/metrics` counters (`handlers/metrics.rs`): `vit_cache_hit_total`, `vit_cache_miss_total`, `radix_image_guard_fired_total`, fed from the tracing events by `metrics_layer.rs`.
- `vit_forward_one_image` prints a `[vit] K2 buffer sizes: ...` line to stderr per image.

Does not exist (names the old doc listed): `laiath_vision_encoder_forward_seconds`, `laiath_vision_tokens_total`, `laiath_vision_encoder_vram_bytes`, `/v1/stats` vision fields, `vision_request_rejected`, the `[vision] encoder forward complete` and `[mrope] sections=` log markers.

## 9. Limits and known gaps

- Video: frame-list input only, see section 11. The ffmpeg `video_url` / mp4 entry is a later phase.
- Anthropic `source.type: "file"`: rejected.
- Video preprocessing (header read, then decode + bicubic resize of up to 768 frames) runs inline at admission on the driver thread and stalls other sessions' decode for its duration; there is no budget or deferral (S1).
- `smart_resize` `assert!`s on an aspect ratio over 200 and is called on the driver thread inside `handle_open`; `run_driver` wraps the whole `driver_loop` in a single `catch_unwind` (`state.rs`), so such an image would end the driver loop rather than return a 400. Code-evident, not reproduced.
- Only one ViT forward at a time (driver thread, single queue). A 16384-token image stalls other sessions' decode for the ViT duration; there is no budget or deferral.
- A multi-megapixel image holds `pixel_values` on the host (up to 65536 rows x 1536 f32) per image for the request lifetime, plus the host embedding cache.
- `mrope_position_delta` is assigned only in cold chunk-1 prefill (`prefill.rs`); no other code path found sets it. After a radix hit on an image-bearing prefix the session starts with delta 0 and replays from `snap_pos`. Whether decode positions are then correct was not verified in code or by a run. UNVERIFIED (checked: grep of all `mrope_position_delta =` assignments across `laiath/crates`). A stale comment at `generate.rs` still claims radix is force-disabled for image requests, which is no longer true.
- A workload runner that prepends an anti-cache prefix to `first["content"]` assumes string content; with list-valued (image) content and anti-cache on it would raise `TypeError`. Not exercised by the WL-13 runs.
- WL-13 has 11 case ids (quant `Q4_K_M-RADIX-MTP-VIT`); the catalogued ones are `doc-classify-9img-synthetic`, `ocr-extract-1img-synthetic`, `circle-position-desc-base64`, `multi-turn-9img-radix-hit`. The other 7 are collectible via `test_wl_13` but have no catalog row.

## 10. Tests (all verified to exist)

- `laiath-model/src/vision_preprocess.rs` tests: `smart_resize` clamps and ties, round-half-even, oracle fixtures.
- `laiath-engine-base/tests/mrope_position_oracle_test.rs`; `mrope.rs` unit tests (no-image identity, grid mismatch errors, `image_chunk_intersection` cases, delta from the full table, `axis_of_slot`, `Arc` sharing of cached embeddings, replay-window invariants).
- `laiath-engine-base/src/model/vit_output_cache.rs` tests (zero budget, bit-identical hit, LRU, pin, bf16 round trip).
- `laiath-engine-base/src/model/vit.rs` (weights-load smoke, config lock), `vit_forward.rs` (stage A/B/C-block0/block26 and full-forward oracles on `mathv-1327.jpg` and a synthetic 1x4x4 grid; GPU, need the mmproj file), `laiath-kernels/tests/pytorch_reference_test.rs` (ViT kernel references), `laiath-model/src/gguf.rs` (`test_mmproj_metadata_matches_hf_vision_config`).
- `state.rs` module `radix_key_view_tests`: hash determinism, image differentiation, vocab-band isolation, key-view substitution, multi-image fold/position/guard cases, segment-boundary eligibility.
- `laiath-api` schema/handler unit tests for data-URI, URL, Anthropic block shapes, PDF-without-PDFium failure; `image_fetch.rs` SSRF tests.
- E2E: WL-13 rows listed in section 9 (needs GPU, mmproj, Q4_K_M + MTP models).

## 11. Video (frame list)

Qwen3.6-35B-A3B accepts a video as an ordered list of already-extracted frames on the OpenAI chat surface. The ffmpeg `video_url` / mp4 entry is a later phase and is not part of this feature. Anthropic surface: unchanged. No measured numbers are recorded here (first quality stage).

### 11.1 API shape

```json
{"type":"video_frames","video_frames":{"frames":["data:image/png;base64,..."],"fps":2.0,"frames_indices":[0,12,24],"total_num_frames":48}}
```

- `frames`: required, 1..=768 entries (`MAX_VIDEO_FRAMES`); each a `data:` URL, http(s) frames are rejected with 400. All frames must share one size.
- `fps`: optional, finite and > 0, default 24.0. `frames_indices`: optional, same length as `frames`, non-decreasing, default `0..n`. `total_num_frames`: optional, >= max index + 1; carried and validated, not used for tokens.
- The server takes the list as given; it never resamples frames.
- Caps: the byte size of a frame list is bounded by the existing 64 MiB route limit (HTTP 413 before the engine). A single temporal group is limited to `MAX_VIDEO_GROUP_PATCHES` = 49152 patches; a request above it is rejected before any pixel decode. Images plus videos per request stay within `MAX_IMAGES_PER_REQUEST`.

### 11.2 Mechanism

- Preprocess (`vision_preprocess.rs`, `VisionPreprocessConfig::video()`): one `smart_resize_video` over all frames (factor 32, total-pixel budget 4096..25165824), bicubic resize, mean/std 0.5, an odd frame count is padded with the last frame, `grid_t = frames/2`, patch row order as the HF processor.
- Prompt: per temporal group `<{ts:.1f} seconds>` text, then the chat template's own `<|vision_start|><|video_pad|><|vision_end|>` wrapper in which only the single `<|video_pad|>` token is replaced by (h/2)*(w/2) copies. The engine keeps the template's outer wrapper tokens (it does not add a second pair) and emits no newline after an image or video placeholder, matching the HF `Qwen3VLProcessor`. This applies to Qwen3.5/3.6 and Qwen4 alike. The group timestamp is the mean of the first and last frame time (`idx/fps`).
- M-RoPE: each temporal group is one t=1 vision span; the timestamp text between groups gets normal text positions.
- ViT: attention, 2D RoPE and position embedding run per temporal group (window h*w), outputs concatenated group-major; no deepstack.
- Splice: one pending item per video holds the envelope and the group spans; each prefill chunk gets one ViT splice per span it intersects, and the ViT output is computed once per video.

### 11.3 Cache and hash

The ViT output cache holds one entry per video (floor of two video-sized entries). The radix key hashes every frame's bytes, `fps` and every frame index, so two videos that differ in any frame or timestamp never share a key past the envelope start.

Radix replay (S1, path `ar`): a hit on a video prefix restores the snapshot and replays the tokens after it, rebuilding the M-RoPE position delta from the video span table and the ViT splice rows of the replay window, including a window that starts inside the envelope. Unit tests: `radix_key_view_video_substitutes_only_envelope_head`, `radix_key_view_video_hash_differs_by_fps_and_indices`, `real_tokens_round_trip_video_envelope`, `video_replay_window_mid_envelope_row_offsets` (`state.rs`, module `radix_key_view_tests`) and `resume_mrope_delta_video_table_equals_full_table` (`mrope.rs`). Feature doc: `docs/features/qwen36-35b-a3b-video-mtp-radix.md`.

### 11.4 Video routing

| request | server | route |
|---|---|---|
| video | DFlash2, DSpark or DSpine draft | AR, logs `video_route_ar reason=spec_path_unverified` |
| video | `--max-concurrent` above 1 | AR solo decode, logs `reason=batched_decode_unverified` |
| video + Qwen MTP head at mc = 1 | MTP head loaded | scheduler MTP route (S2): the head drafts with the session M-RoPE delta, the main model verifies (`scheduler_mtp_route_open` in `state.rs`; `docs/features/qwen36-35b-a3b-video-mtp-radix.md` section 7) |
| video, legacy blocking MTP bypass | `mtp_mode.pool_size() <= 1` | stays closed to video (it would skip the chunk cut and the slot radix replay) |

Batched video decode stays out of scope.

### 11.5 Cases

Validation cases cover: preprocess oracle, M-RoPE oracle, per-group ViT oracle, image path unchanged, end-to-end answer and the registry row.

Task `12-24-qwen3-6-35b-a3b-vision-image-video-with-mtp-and-radix-cache` (video radix on the AR path, driver `workloads/modelenable/vision/vl_video_cache.py`): V01 (canary), V02 (cheap default-chunk pair, content-sensitivity control, coordinate check), V04 (10-clip radix, near-duplicate videos never hit), V05 (in-envelope hit rung, long video), V06 (image radix baseline), V07 (multi-turn video), V08 (streaming on a hit), V10 (registry row). Video radix is verified by these cases, not by section 11 alone.

## 12. Qwen4-35B-A3B (engine arch `Qwen4Moe`)

Qwen4-35B-A3B serves images and video through the same admission, ViT splice and M-RoPE path as sections 1 to 11, with `--mmproj` pointing at its own mmproj GGUF. Numbers below come from the task's validation run logs at commit `b00b564f0`; the Qwen4 vision checks, including the Qwen3.6 vision regression check, all passed there.

### 12.1 Routing and arch

- Routed quant: `UD-Q4_K_M` only. `UD-IQ4_NL` is not routed.
- The GGUF arch string `qwen4exp` is shared with Qwen3.8 Flash Next. `ModelArch::from_gguf` selects `Qwen4Moe` on the fused tensor `blk.0.attn_qkv_gate.weight`; Flash Next keeps vision off.
- Video keeps the chat template's outer `<|vision_start|>` / `<|vision_end|>` and replaces only the `<|video_pad|>` token, with no newline after image or video placeholders (section 11.2). The change is shared with Qwen3.5/3.6, and the Qwen3.6 vision regression check passed. That check needs the Qwen3.6 mmproj at `models/Qwen3.6-35B-A3B-mmproj-BF16.gguf` (from `unsloth/Qwen3.6-35B-A3B-GGUF`, 902822624 bytes).
- Radix on `Qwen4Moe`: GDN snapshot reuse happens only at prefill-chunk-end rungs (`RADIX_CHUNK = 256`).
- Batch limitation: a Qwen4 server with several slots routes an image request to the solo AR path; this is proven by the unit test `q4m_image_routes_solo_ar` only. The end-to-end batch leg needs a box of at least 40 GB (`--route-mode mtp,batch`) and was not run: a 4-slot batch server does not fit on the 32 GB test box (an accepted limitation; see `mem_guard_run.py`).

### 12.2 Memory on the 32 GB UMA iGPU box (Panther Lake)

- The kernel `ttm pages_limit` must be at least 5.78M pages (6.2M was used; a runtime write that reverts at reboot).
- Resident weights are about 23.7 GB and headroom is thin: a solo Q4_K_M server peaks near 28.7 of 28.9 GB.
- An xe `VM worker error: -12` (ENOMEM) kills the GPU VM and surfaces as `DEVICE_LOST`. It was seen once as a first-run failure of the vision smoke check and passed on a rerun on unchanged code. The mechanism is unproven (no memory trace was taken).

### 12.3 Oracle and criteria

- HF reference: loaded text-first; video uses `video_metadata` with `do_sample_frames=False`; the rope index and the ViT come from `Qwen4MoeForConditionalGeneration` -> `model.model`; the ViT is built on CPU in f32.
- The box oracle dependencies (torch CPU, transformers, safetensors, PIL, numpy, tiktoken, xgrammar, torchvision, pytest, requests) live in a user venv; the driver has an oracle-deps preflight.
- ViT criterion: `min_cos >= 0.95`, `p50_cos >= 0.997`, fraction of rows below 0.99 at most 2%, `max_rel <= 0.40`. Measured worst case: 0.9808 / 0.9998 / 0.5% / 0.2253.
- Chunk-equivalence rule (smoke driver): only the first divergent token is judged, and its top-2 logprob margin must be below `NEAR_TIE_MARGIN = 3.5` on both sides. The constant is borrowed from the Qwen3.6 text checks and was not measured on vision.
- Video group counting: `video_groups` counts only a `<|vision_start|>` immediately followed by the `<|video_pad|>` token.

### 12.4 Running the tests

- Cargo tests for the Qwen4 builders need `--features sycl`; the `gguf_guard` integration test does not. A run that executes 0 tests is not a pass.
- The guard test reads `LAIATH_GUARD_QWEN4_35B_A3B_GGUF`; export it so every test sees it.

### 12.5 Not covered

- Q5_K device-vs-host embedding equivalence and the argmax leg of the host-embedding round-trip check are not covered.
- The batch image leg (section 12.1).
