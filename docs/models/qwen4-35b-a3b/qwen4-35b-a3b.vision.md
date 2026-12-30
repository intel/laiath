# Qwen4-35B-A3B vision (image and video) support

Engine arch `Qwen4Moe`. Moved from `docs/features/qwen3vl-vision-support.md` section 12 so the per-model evidence lives with the model; the shared Qwen3-VL vision mechanism stays in that feature doc.


Qwen4-35B-A3B serves images and video through the same admission, ViT splice and M-RoPE path as sections 1 to 11, with `--mmproj` pointing at its own mmproj GGUF. Numbers below come from the task's validation run logs on the 32 GB box (see the PR for the code state). The Qwen4 vision and coverage checks passed, and so did the Qwen3.6 vision regression sweep. The coverage numbers are in `docs/features/qwen3vl-vision-support.md` section 12 "Coverage follow-up".

## 1 Routing and arch

- Routed quant: `UD-Q4_K_M` only. `UD-IQ4_NL` is not routed.
- The GGUF arch string `qwen4exp` is shared with Qwen3.8 Flash Next. `ModelArch::from_gguf` selects `Qwen4Moe` on the fused tensor `blk.0.attn_qkv_gate.weight`; Flash Next keeps vision off.
- Video keeps the chat template's outer `<|vision_start|>` / `<|vision_end|>` and replaces only the `<|video_pad|>` token, with no newline after image or video placeholders (section 11.2). The change is shared with Qwen3.5/3.6; its Qwen3.6 vision regression sweep passed in the first matrix and again in the coverage run (case V09). The sweep needs the Qwen3.6 mmproj at `models/Qwen3.6-35B-A3B-mmproj-BF16.gguf` (from `unsloth/Qwen3.6-35B-A3B-GGUF`, 902822624 bytes).
- Radix on `Qwen4Moe`: GDN snapshot reuse happens only at prefill-chunk-end rungs (`RADIX_CHUNK = 256`).
- Batch: a Qwen4 server with several slots routes an image or video request to the solo AR path (`q4m_image_ar`; unit test `q4m_image_routes_solo_ar`); at `--max-concurrent 1` image and video requests may take the speculative route (see the DFlash2 item and section 6). Verified end to end on the 32 GB box with `--max-concurrent` 2, 3 and 4 at `--max-ctx 4096` (4 slots also at 8192): concurrent distinct text requests equal their solo output, and a concurrent image, video and text mix equals the solo reference, with no hang and no kernel fault. Headroom is thin (about 1.9 GB (2 slots) down to 1.2 GB (4 slots) available after the first batch round), so `--max-ctx` must stay small. See section 12.6.
- Text radix: the Qwen4Moe default `prefill_chunk_size` is 4096, so a text prompt shorter than that is one chunk and keeps no GDN rung: `m2_radix_hit` stays false (KV blocks are still shared, `m2_radix_kv_matched_tokens`). A text snapshot hit needs a prompt longer than the chunk, or a smaller `--prefill-chunk-size` (256 gives a hit at 768 of 1007 tokens). Image and video prompts keep a rung after each visual, so they hit at the default.
- DFlash2 on a Qwen4Moe target: `--dflash2-draft` speculates at `--max-concurrent 1` and, on the iGPU too, at `--max-concurrent 3` through the batched DFlash2 engine (`DF2-ROUTE route=df2_batch`; a visual request at more than one slot stays on AR with `reason=images`; a Qwen3.6 target always refuses). At `--max-concurrent 1` an image or video request runs DFlash2 (`route=spec`); a request that asks for logprobs on an image stays on AR. The pre-flight over-commit guard (ADR-016 Change 6) exists only on the DFlash2 path and assumes one prefilling request (`n_prefilling` is fixed at 1); it refuses DFlash2 requests on the 32 GB box once live USM is about 26 GB: see section 12.6. Requests on the AR, MTP and batched paths are not checked by it. A client reads the route of its own request from `usage.route` and `usage.route_reason` (the values the `[route]` / `DF2-ROUTE` stderr line prints, for example `spec`/`ar`/`df2_batch` and `ok`/`images`/`pool_full`) in the non-streaming response and in the final streaming usage chunk; both fields are omitted for every other model.

## 2 Memory on the 32 GB UMA iGPU box (Panther Lake)

- The kernel `ttm pages_limit` must be at least 5.78M pages (6.2M was used; a runtime write that reverts at reboot).
- Resident weights are about 23.7 GB and headroom is thin: a solo Q4_K_M server peaks near 28.7 of 28.9 GB.
- An xe `VM worker error: -12` (ENOMEM) kills the GPU VM and surfaces as `DEVICE_LOST`. It was seen once as a first-run failure of the vision smoke check and passed on a rerun on unchanged code. The mechanism is unproven (no memory trace was taken).
- Request-time scratch is not in any startup gate (the fit gate runs only under `LAIATH_MEM_BUDGET_GIB`). With mc 4 and ctx 8192 the engine is at 28.6 of 31.2 GB when ready (pool cushion 3, 1544 blocks, 2.4 GB), the first request needs 1.8 GB of prefill scratch plus a workspace of 1.9 GB and growing about 0.13 MB per prompt token, and the host runs out of memory. The big-ctx MTP mix legs (max-ctx 8192 and max-ctx 12288) therefore start the server with `--prefill-chunk-size 1024` and `LAIATH_POOL_CUSHION=1` (pool 520 blocks, 0.8 GB). Measured with both knobs, prompts of 1272, 2898 and 5083 tokens kept at least 1.2 GB free. Their reference is the solo reply of the same server, so the knobs do not change the verdict; the cost is less radix retention in those legs only.

## 3 Oracle and criteria

- HF reference: loaded text-first; video uses `video_metadata` with `do_sample_frames=False`; the rope index and the ViT come from `Qwen4MoeForConditionalGeneration` -> `model.model`; the ViT is built on CPU in f32.
- The box oracle dependencies (torch CPU, transformers, safetensors, PIL, numpy, tiktoken, xgrammar, torchvision, pytest, requests) live in a user venv; the driver has an oracle-deps preflight.
- ViT criterion: `min_cos >= 0.95`, `p50_cos >= 0.997`, fraction of rows below 0.99 at most 2%, `max_rel <= 0.40`. Measured worst case: 0.9808 / 0.9998 / 0.5% / 0.2253.
- Chunk-equivalence rule (smoke driver): only the first divergent token is judged, and its top-2 logprob margin must be below `NEAR_TIE_MARGIN = 3.5` on both sides. The constant is borrowed from the Qwen3.6 text checks and was not measured on vision.
- Video group counting: `video_groups` counts only a `<|vision_start|>` immediately followed by the `<|video_pad|>` token.

## 4 Running the tests

- Cargo tests for the Qwen4 builders need `--features sycl`; the `gguf_guard` integration test does not. A run that executes 0 tests is not a pass.
- The guard test reads `LAIATH_GUARD_QWEN4_35B_A3B_GGUF`; export it so every test sees it.

## 5 Not covered

- DropKV eviction across an image span is not checked (UNVERIFIED, also listed in `docs/features/qwen3vl-vision-support.md`).
- The "equal solo" verdicts for 4 slots rest on `--prefill-chunk-size 1024` and `LAIATH_POOL_CUSHION=1`; there is no startup gate for request-time scratch, so other settings at 4 slots and `--max-ctx` 8192 can run the host out of memory on the first request (section 12.6).
- The near-tie margin 3.5 is borrowed from Qwen3.6 text and is not measured on vision inputs.
- Q5_K device-vs-host embedding equivalence and the argmax leg of the host-embedding round-trip check are not covered.

## 6 Post-vision verification on the 32 GB box (follow-up of the Qwen4 vision merge)

Setup: Qwen4-35B-A3B `UD-Q4_K_M` with its BF16 mmproj on the 32 GB Panther Lake box, greedy, 64 new tokens, thinking off, one server at a time. The criterion is the section 12.3 near-tie rule (first divergent token, top-2 margin below 3.5).

| Feature | Text | Image | Video |
|---|---|---|---|
| Radix | hit with `--prefill-chunk-size 256` (see below) | re-sent hit equals cold | re-sent hit equals cold |
| Batch decode (`--max-concurrent` 2, 3, 4, `--max-ctx 4096`) | each request equals its solo output | solo AR route, equals reference | solo AR route, equals reference |
| MTP (solo) | equals AR, accepts drafts | spec route, equals AR or near-tie (accept rate 0.702) | spec route, equals AR (4 frames; 8 and 16 frames equal the AR reference) |
| DFlash2 (`--max-concurrent 1`) | equals AR, accepts drafts | spec route, equals AR or near-tie | spec route, equals AR |
| MTP, several slots (2 to 4) | equals solo | visual rows on AR route, mix equals solo | visual rows on AR route, mix equals solo |

- Radix: snapshot reuse is at chunk-end rungs only, and the default `prefill_chunk_size` is 4096, so a text prompt shorter than that has no rung (`m2_radix_hit` false, KV blocks still shared). With `--prefill-chunk-size 256` a 1007-token prompt hits at 768 tokens, and a shared prefix with a different tail also hits and equals its reference. Image and video prompts keep a rung after each visual, so they hit at the default. After such a hit the decode positions are correct: the output equals the cold output.
- Near-tie: the cold text request at chunk 256 differs from the 4096-chunk reference at the first token with margin 0.255, and the radix hit reproduces the cold text. This is the chunk-size numeric effect of section 12.3, not a radix defect.
- Batch: `--max-concurrent` 2 to 4 fit at `--max-ctx 4096`, with about 1.9 GB (2 slots) down to 1.2 GB (4 slots) of available memory left after the first batch round; 4 slots at `--max-ctx` 8192 equal solo, and MTP-on 4 slots at 8192 and 12288 equal solo only with `--prefill-chunk-size 1024` and `LAIATH_POOL_CUSHION=1` (case knobs on this 32 GB box; there is no engine default fit check yet).
- DFlash2: `--max-concurrent` 3 routes to AR. At the default 2048 MB transient headroom the pre-flight over-commit guard (ADR-016 Change 6) refuses a request once about 26 GB is live (28130 MB projected against a 27429 MB ceiling at `--max-ctx` 8192; `--max-ctx` 4096 saves only about 100 MB, still over the ceiling). Starting the server with `LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB=1024` lets short requests pass; the 1024 MB value was only tested with prompts up to about 1000 tokens. DFlash2 radix resolves off (`[dflash2] radix on=0`), so no radix hit is expected there. The DFlash2 acceptance histogram is now printed and captured (text: `accept_len_mean` 2.370; image 2.258; video 2.333 at the PR head; see section 12 of the feature doc).
- Measured in the coverage run: MTP and DFlash2 speculation on image and video at `--max-concurrent 1`, batched MTP on text at 2 to 4 slots, `--max-ctx` 8192 and 12288 with 4 slots (with the two knobs above), and videos of 8 and 16 frames. Also measured: the Qwen3.6 vision regression sweep (V09): DFlash2 is refused by design for Qwen3.6 (`Qwen35Moe`), and MTP on video runs through the embedded draft head.
- The `memtrace` `event="leak"` warnings printed after each request are the per-tag live-byte summary that `GpuSessionCache::drop` dumps before teardown (`vram_tracker::dump_summary`); a tag with live bytes (weights, KV) is reported under that name, so they are not leaks.
