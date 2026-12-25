---
feature_id: qwen36-35b-a3b-video-mtp-radix
feature_name: Qwen3.6-35B-A3B Video Input with Radix Prefix Cache and MTP
status: IN_PROGRESS
last_reviewed: 2026-12-24
type: feature_spec
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Feature: Qwen3.6-35B-A3B video with radix cache and MTP

Video (frame list) input on Qwen3.6-35B-A3B (`UD-Q4_K_M` plus the BF16 mmproj) with the radix prefix cache. Image input is the regression baseline and must not change. This doc records the S1 (quality) result on path `ar` (autoregressive decode). The measurement contract is sections 3 (Test Log Markers) and 6 (Correctness Contract) of this doc; the base video mechanism is `docs/features/qwen3vl-vision-support.md` section 11. No measured numbers are recorded here (quality session).

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-13
    model: Qwen3.6-35B-A3B
    quant: UD-Q4_K_M
    direction: unknown  # repeat-prefix TTFT benefit expected; not measured in S1
    magnitude: null  # quality session: no timing is claimed
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

A video request carries an envelope of vision tokens whose embeddings come from the ViT, not from token ids. For the radix cache the engine replaces the envelope head with synthetic ids derived from a hash of every frame's bytes, the `fps` and every frame index, so two requests with the same video and the same leading text share a radix path and two videos that differ in any frame or timestamp never do. On a hit the engine restores the GDN and KV snapshot at the matched position and replays only the tokens after it, rebuilding the M-RoPE position delta and the remaining ViT splice rows for the replayed window. The expected result is that a repeated or shared-prefix video request produces the same output as a cold run while skipping most of the prefill. In S1 the video request always decodes on the AR path and a server with a speculative draft logs `video_route_ar`; in S2 a video request at `--max-concurrent 1` on an MTP server takes the scheduler MTP route (section 7), while DFlash2, DSpark, DSpine and `--max-concurrent` above 1 stay AR. On a GDN model an image or video prompt ends a prefill chunk at the end of every image or video block (`laiath/crates/laiath-engine/src/prompt_hint.rs` `vision_block_ends`, applied by the scheduler's `set_vision_boundaries`; not under a prefill group or a forced prompt-offset hint, and not when the chunk before an end would be 64 rows or fewer or the tail after it fewer than 2 rows), so a repeat, a shared-prefix request or the next turn of a conversation with several images or videos has a GDN snapshot rung past each block. A radix replay also stops at the first block end past its snapshot and runs the remaining chunks the same way, so a hit computes the same chunk shapes as the cold prefill. The bf16-input prefill GEMM uses the deterministic oneDNN primitive by default (opt-out `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=0`), which makes the radix-off reference repeatable.

## 2. Exposed Metrics

- `/v1/stats` JSON (`laiath_metrics.features`): `laiath_metrics.features.m2_radix_hit` and `laiath_metrics.features.m2_radix_matched_tokens` (`laiath/crates/laiath-api/src/engine.rs`); the KV-tree match `m2_radix_kv_matched_tokens` (`engine.rs`) is reported without a reused snapshot.
- Counters inherited from the vision feature: `vit_cache_hit_total`, `vit_cache_miss_total`, `radix_image_guard_fired_total`.
- Structured log events: `video_route_ar` (`laiath/crates/laiath-engine/src/state.rs`), with `reason=spec_path_unverified` or `reason=batched_decode_unverified`; `video_snapshot_boundary` (logged for image and video prompts) with fields `req_id`, `p`, `prompt_len` (`laiath/crates/laiath-engine/src/state.rs`); `vit_splice_rows` under `LAIATH_TRACE_SPLICE_ROWS` (diagnostics build; `laiath/crates/laiath-engine-base/src/model/forward/qwen/prefill.rs`).
- MTP (S2): `/v1/stats` `laiath_metrics.features.m5_mtp_drafted` and `laiath_metrics.features.m5_mtp_accepted` count drafted and accepted draft tokens; the driver reads them as deltas around each MTP-on request and reports the accept rate, never thresholded (section 7). Structured log event `mtp_prefill_mrope_delta` (section 7).

## 3. Test Log Markers

```yaml
markers:
  - name: video_route_ar
    regex: "video_route_ar .*reason=(spec_path_unverified|batched_decode_unverified)"
    emitted_by: laiath-api server log on a video request with a spec draft or several slots
    log_artifact: the case server log
  - name: vlc_pair
    regex: "^VLC PAIR leg=\\S+ clip=\\S+ ref=(off|cold) hit=[01] snap=\\d+ kv=\\d+ replayed=\\d+"
    emitted_by: workloads/modelenable/vision/vl_video_cache.py
    log_artifact: validation run log of cases V02, V04-V08
  - name: vlc_pass
    regex: "^VLC PASS$"
    emitted_by: workloads/modelenable/vision/vl_video_cache.py
    log_artifact: validation run log of cases V01, V02, V04-V08
  - name: vlc_mtp
    regex: "^VLC MTP tag=\\S+ drafted=\\d+ accepted=\\d+ rate=\\S+ completion_tokens=\\d+"
    emitted_by: workloads/modelenable/vision/vl_video_cache.py
    log_artifact: validation run log of the MTP cases, one line per MTP-on reply
  - name: vlc_mtpleg
    regex: "^VLC MTPLEG leg=\\S+ reqs=\\d+ .* ok=[01]"
    emitted_by: workloads/modelenable/vision/vl_video_cache.py
    log_artifact: validation run log of the MTP cases, one line per leg
  - name: vlc_mtproute
    regex: "^VLC MTPROUTE pool=\\S+ .* ok=[01]"
    emitted_by: workloads/modelenable/vision/vl_video_cache.py
    log_artifact: validation run log of the route case
  - name: mtp_prefill_mrope_delta
    regex: "mtp_prefill_mrope_delta.*mtp_delta=-?\\d+.*session_delta=-?\\d+.*branch=(shared_skip|degenerate|full_skip|warm|cold)"
    emitted_by: laiath-api server log, one line per scheduler MTP prefill call
    log_artifact: the case server log
```

The driver line contract (`VLC PAIR`, `VLC LEG`, `VLC CONTROL`, `VLC COORD`, `VLC MIDENV`, `VLC STREAM`, `VLC CANARY`) is defined by the driver `workloads/modelenable/vision/vl_video_cache.py` (one line per request or leg).

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `qwen3vl-vision-support` (video preprocess, ViT splice, M-RoPE; section 11 of its spec)
- Feature: `radix-attention`
- Feature: `mtp-speculative-decoding` (S2 only; not exercised in S1)

### 4.2 Impacts

```yaml
impacts:
  - feature_id: qwen3vl-vision-support
    kind: reshapes
    reason: "adds the video radix hit and replay contract (section 11.3 to 11.5) and unit tests on the radix key view and the resume M-RoPE delta"
    coverage_added: "laiath/crates/laiath-engine/src/state.rs::radix_key_view_video_substitutes_only_envelope_head"
  - feature_id: radix-attention
    kind: co-activates
    reason: "a video envelope key with an in-envelope replay window is a combination radix alone does not exercise"
    coverage_added: "laiath/crates/laiath-engine/src/state.rs::video_replay_window_mid_envelope_row_offsets"
```

### 4.3 Triggered by others

No other feature is triggered by this one.

## 5. Status and Evidence

- Status: IN_PROGRESS (path `ar`, claimed level `proposed` until the S1 cases pass at HEAD).
- Merge PR / commit: not merged.
- Covering tests (unit):
  - `laiath/crates/laiath-engine/src/state.rs::radix_key_view_video_substitutes_only_envelope_head`
  - `laiath/crates/laiath-engine/src/state.rs::radix_key_view_video_hash_differs_by_fps_and_indices`
  - `laiath/crates/laiath-engine/src/state.rs::real_tokens_round_trip_video_envelope`
  - `laiath/crates/laiath-engine/src/state.rs::video_replay_window_mid_envelope_row_offsets`
  - `laiath/crates/laiath-engine-base/src/model/forward/qwen/mrope.rs::resume_mrope_delta_video_table_equals_full_table`
- Covering e2e cases (GPU, one card): V01 (canary), V02 (cheap default-chunk pair, control, coordinate check), V04 (10-clip radix, near-duplicate never hits), V05 (in-envelope hit rung, long video), V06 (image baseline), V07 (multi-turn), V08 (streaming on a hit); V10 is the registry check. Driver `workloads/modelenable/vision/vl_video_cache.py`, fixture extractor `workloads/modelenable/vision/video_frames_extract.py`.
- Known gaps: the S2 MTP route for video at `--max-concurrent 1` is in code (section 7) but its MTP cases have not passed yet; video with a DFlash2, DSpark or DSpine draft and batched video (S3) stay on AR; ffmpeg mp4 entry; no timing or accept-rate numbers.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: video-radix-key-content-sensitive
    type: state_invariant
    claim: "The radix key of a video request differs whenever any frame, the fps or any frame index differs, and only the envelope head is substituted."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-engine/src/state.rs
    expected_tests:
      - laiath/crates/laiath-engine/src/state.rs::radix_key_view_video_substitutes_only_envelope_head
      - laiath/crates/laiath-engine/src/state.rs::radix_key_view_video_hash_differs_by_fps_and_indices
    negative_tests:
      - laiath/crates/laiath-engine/src/state.rs::radix_key_view_video_hash_differs_by_fps_and_indices
    counterexample_paths:
      - "Two videos with identical frames but different fps share a key and the second reuses the first's snapshot."
    failure_mode: "A near-duplicate video returns the answer of another video."
    metrics_or_markers:
      - laiath_metrics.features.m2_radix_hit
    owner_lens: features
  - id: video-radix-hit-equals-cold
    type: design_invariant
    claim: "A radix hit on a video prefix, including a replay window that starts inside the envelope, gives the same output as radix off for the same request."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen/mrope.rs
      - laiath/crates/laiath-engine/src/state.rs
    expected_tests:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen/mrope.rs::resume_mrope_delta_video_table_equals_full_table
      - laiath/crates/laiath-engine/src/state.rs::video_replay_window_mid_envelope_row_offsets
    negative_tests:
      - workloads/modelenable/vision/vl_video_cache.py
    counterexample_paths:
      - "A hit resumes with a zero M-RoPE position delta, so decode positions are shifted against the cold run."
    failure_mode: "Output diverges between a cold and a hit run of the same video."
    metrics_or_markers:
      - "^VLC PAIR"
    owner_lens: features
```

## 7. Video MTP (spec_solo)

A video request on a Qwen3.6 server that loads the MTP head (`--mtp-gguf`) and runs at `--max-concurrent 1` takes the scheduler MTP route: the MTP head drafts, the main model verifies, and the request keeps the slot path of section 1.2 (the prefill chunk cut at each vision block end and the slot radix replay).

Route rule (`scheduler_mtp_route_open` in `laiath/crates/laiath-engine/src/state.rs`, table test `video_route_tests::scheduler_mtp_route_table`):

1. The only changed term is `!(has_video && max_concurrent > 1)` in place of `!has_video`: video at `max_concurrent` 1 is open; video at `max_concurrent` above 1 keeps the AR route and logs `video_route_ar reason=batched_decode_unverified` (batched video decode stays excluded).
2. The fallback log predicate `mtp_not_used_ar_fallback` uses the same term.
3. `video_ar_route_reasons` no longer receives the MTP head as a draft-spec term: a server with only the MTP head logs no `video_route_ar` for video at `max_concurrent` 1; a server with a DFlash2, DSpark or DSpine draft still logs `reason=spec_path_unverified`.
4. Stays AR for video: `max_concurrent` above 1, DFlash2, DSpark, DSpine, and the legacy blocking MTP bypass (`legacy_mtp_bypass_taken` keeps `!has_video`: that route returns before the scheduler add path and would skip the chunk cut and the slot radix replay).

Delta rule: `step_spec_mtp_prefill` gives the MTP head the main model's M-RoPE decode delta, `resume_mrope_delta(session delta, session position table)` (`laiath/crates/laiath-engine-base/src/model/forward/qwen/mrope.rs`), on every branch (shared-KV skip, degenerate, full skip, warm, cold) instead of 0; the legacy MTP route already mirrors the session delta. A video table always compresses positions, so a video request's delta is negative; a text request has no table and keeps 0. Each call logs one `mtp_prefill_mrope_delta` info line with `mtp_delta` (the buffer value the head reads, read back after the taken branch), `session_delta` and `branch`. Unit pin: `resume_mrope_delta_video_table_equals_full_table`.

MTP-off reference: a request carrying the extra `engine.disable_mtp=1` skips the MTP route; with `engine.disable_radix=1` as well it is the base (MTP off, radix off) every MTP-on output is compared to. The greedy verdict is the near-tie rule of `docs/features/model-forward-contract.md` section 5.6, applied one-sided because the MTP-on side returns no logprobs.

Accept rate: `m5_mtp_drafted` and `m5_mtp_accepted` (section 2), reported per request (`VLC MTP`) and per leg (`VLC MTPLEG`); never thresholded. Markers: `VLC MTP`, `VLC MTPLEG`, `VLC MTPROUTE` (section 3).

MTP with radix: a cold run, a repeat and a shared-prefix request on video and on image, MTP on and radix on, must equal the base text; every radix entry a hit reads was inserted by an MTP request. Image is the regression baseline and must not change.

Cases: the MTP validation cases (route, cheap, full, image, long, conversation, stream and media-cap legs, the `--max-concurrent 2` default regression, and the registry row check) drive `workloads/modelenable/vision/vl_video_cache.py` against a real server.
