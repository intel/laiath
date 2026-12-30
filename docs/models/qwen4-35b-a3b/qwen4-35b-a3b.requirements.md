---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Qwen4-35B-A3B (Unsloth UD-Q4_K_M, GGUF arch tag `qwen4exp`, engine arch `Qwen4Moe`) Requirements

## Frontmatter

```yaml
model_id: qwen4-35b-a3b
model_name: Qwen4-35B-A3B (UD-Q4_K_M, engine arch Qwen4Moe)
hf_url: https://huggingface.co/Qwen/Qwen4-35B-A3B
last_reviewed: 2026-12-06
```

Source of every measured number below: the stage 1 (S1) quality run logs. Anything not read from a log is marked unverified.

## 1. Identity

- HF reference: `Qwen/Qwen4-35B-A3B` (HF text model `qwen4_moe`; safetensors under `$LAIATH_MODEL_DIR/Qwen4-35B-A3B`). GGUF repo: `unsloth/Qwen4-35B-A3B-GGUF`, directory `UD-Q4_K_M`, Hugging Face revision `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`.
- Artifact (2 shards, `$LAIATH_MODEL_DIR/Qwen4-35B-A3B-GGUF/`): `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (23,664,328,800 B, sha256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`) and `-00002-of-00002.gguf` (11,520,258,240 B, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`).
- Earlier first shard: the repo replaced it with a file of the same size. The S1 quality stage and the tokenizer and reference-sequence records under `tools/tok-conformance/` and `workloads/modelenable/refseq/` name the earlier one, sha256 `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76`; the two files have not been compared. The [expert offload results](../../features/moe-expert-ssd-offload.md#125-three-tier-offload-results-on-arc-pro-b50-and-b70) were measured with the current one.
- Dims: hidden 2048, 40 decoder layers (block 40 is the embedded `nextn` MTP block, not loaded in S1), 16 q / 2 kv heads, head dim 256, 256 routed experts top-8 (ffn 512) plus a shared expert, GDN inner 4096, 4x hyper-connection residual (low rank 256), hashed n-gram PLE (row width 128), layers `(GDN GDN GDN FA) x 10` (FA at `(i+1) % 4 == 0`), vocab 248320, KV 25,600 B per token (10 FA layers x (K+V 2048 + index row 512)).
- Dtypes: Q5_K (experts gate/up L32-40, down L0-31, `token_embd`), Q4_K (gate/up L8-31), IQ4_XS (gate/up L0-7), Q6_K (down L32-39), Q8_0 (attention/GDN/shared/hc), BF16, F32 (router), IQ4_NL (PLE table, shard 2, host side).
- Stop ids `[248044, 248046, 248054, 248071]`; `<think>` 248068 / `</think>` 248069.
- Thinking levels: template default on; `reasoning_effort` levels xhigh / high / low / off (see section 7, effort surfaces).
- Context: the GGUF declares 1,048,576. **Stage max context in S1 is 32768**; the long_context capability is not part of this stage. Capacity inequality (one Arc Pro B70): `W_dev + KV_pool + GDN_slots + S_scratch <= F_free`, i.e. 23.42e9 + 1.69e9 (1032 pool blocks x 1,638,400 B at `max_ctx` 32768, `max_concurrent` 1) + ~0.32e9 + ~2.0e9 = 27.43e9 <= 34.20e9 B free, margin 6.77e9 B. The scratch term is an unmeasured estimate.

## 2. Loader Path

- Discriminator: `ModelArch::from_gguf` maps `general.architecture = qwen4exp` to the peer arch `Qwen4Moe` when the tensor `blk.0.attn_qkv_gate.weight` exists (the fused roles exist only in this GGUF). Qwen3.8 Flash Next shares the GGUF arch name `qwen4exp` and keeps `Qwen4Exp`; Qwen4-35B-A3B is a **new, separate path** (copied modules, no shared branches), not coupled to Flash Next.
- Arch modules: `laiath/crates/laiath-engine-base/src/model/arch/qwen4moe.rs`, `qwen4moe_kv.rs`, `qwen4moe_ple.rs`; forward: `laiath/crates/laiath-engine-base/src/model/forward/qwen4moe.rs`, `qwen4moe_attn.rs`, `qwen4moe_moe.rs`, `qwen4moe_prefill.rs`; arch selection in `laiath/crates/laiath-engine-base/src/model/config.rs`.
- Chat template identity gate: `QWEN4_35B_A3B_TEMPLATE_FINGERPRINT` in `laiath/crates/laiath-model/src/arches.rs`.

## 3. Supported Quantization Formats

```yaml
formats:
  - format: UD-Q4_K_M mix (Q4_K, Q5_K, Q6_K, IQ4_XS experts; Q8_0 dense; IQ4_NL PLE table)
    code_path: laiath/crates/laiath-engine-base/src/model/arch/qwen4moe.rs
    status: IN_PROGRESS
```

## 4. Validated Workloads

- S1 quality cases covered: 2a (greedy output check), 2b-1 (self-consistency KL), 2b-2 (KL against a BF16 reference), 2c at 8K and 32K context (structure checks), tokenizer/template conformance, thinking and tool calls, and replay.

## 5. Features Exercised

- Hyper-connections - `hyper-connections`
- Hashed n-gram per-layer embedding - `hashed-ngram-per-layer-embedding`
- Model-level thinking, tools, logprobs, streaming, completions - `qwen4moe-model-support`

## 6. Status

- Status: Testing (S1 quality stage); the served default is not run-to-run deterministic for long one-shot prefills (first item of section 7).
- Merge PR: pending
- Evidence: 2a PASS (knob off), 2b-2 PASS (knob on), 2c at ctx 28672 with `--max-ctx 32768` PASS.

## 7. Known LAIATH-Specific Limitations

- **Prefill run-to-run determinism (fixed after S1).** In S1 the served default was NOT run-to-run deterministic for a one-shot prefill of more than 64 tokens: the oneDNN dense prefill primitives (`laiath/crates/laiath-kernels/sycl/prefill_gemm_quant.cpp`, `pgq_get_or_build` and the shared-expert pair GEMM) were built without `set_deterministic` unless `LAIATH_PREFILL_ONEDNN_DETERMINISTIC` was set. Since a later fix they are deterministic by default (`0`/`off` opts out); the bf16-input `_det` GEMM follows the C++ default (on unless `0`/`off`) and only the f32-input fallback skip stays opt-in under `=1`. Evidence on an Arc Pro B70 (`laiath/crates/laiath-core/tests/q4m_prefill_r2r_test.rs`, n=608/2065/4471, 4 repeats): before the fix the default env differed in every repeat-vs-reference logits row (up to 248320 elements, max abs 2.9) and in GDN/KV/indexer state, the knob=1 arm was bit-equal, and the deterministic kernels cost no measurable prefill time (100.30 vs 100.42 ms at n=608, 524.47 vs 526.45 ms at n=4471). The S1 evidence below predates the fix and names, per case, whether it ran with the knob.
- **Knob state per S1 case.** Knob on for most S1 cases (the logs echo the environment); knob off for the 2a run and one 2b-1 run. The S1 evidence is therefore a mix and each claim names its arm.
- **2b-1 bounds are PROXY gross-defect bounds.** The `2b1.qwen4_35b_a3b.*` rows of `workloads/modelenable/thresholds.json` are `PROXY:` bounds set at 1.5 x the served default's measured spread. The 2b-1 PASS results is gross-defect sanity with no statistical power claim, not a tight self-consistency claim. The `kl_max` clauses (1.8) have no power (above the 1.74 control); the `kl_mean` clauses carry the gate. Bit-repeatability with the knob is the repeat run's claim (all 16 prompts). Numbers:
  - 2b-1 run (knob on, chunk 64): a-b `kl_mean=0.0039233` (bound 0.01), a-c `0.00374765` (0.01), b-c `0.00596302` (0.0086); `kl_max` 0.38346 / 0.158697 / 0.682811 (bound 1.8); `ME_2B1 PASS`.
  - 2b-1 run (knob not exported in the command, chunk 16, median of 3 reps): a-b `kl_mean=0.00335096` (0.01), a-c `0.00412767` (0.01), b-c `0.00585453` (0.015); `kl_max` 0.198507 / 0.0920474 / 0.255882 (1.8); `ME_2B1 PASS`. The log prints no `ME_ENV` line.
- **2b-2 against BF16.** Passing run (knob on, `ME_ENV ... LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1`, reference_level=full): `kl_mean=0.0220209` (bound 0.1), `kl_p99=0.356747` (bound 1), `top1_lo95=0.949819` (bound 0.8). The bounds are the PROXY `2b2.q5_k.*` rows (the q4_k row reused one k-quant step up). **The BF16 reference needed a fix before it measured anything:** the earlier 2b-2 run compared the engine against a broken reference model (`hf_ref_qwen4moe.py` did not apply the PLE norm +1); a later fix corrected it and keyed the reference cache on its source. Only the post-fix run measures the engine. Non-gating extra run with the knob not exported in the command: `kl_mean=0.0229177`, `kl_p99=0.432443`, `top1_lo95=0.955102`, PASS. Its command exports no `LAIATH_PREFILL_ONEDNN_DETERMINISTIC` and passes no `--env-allow`, so `me_2b.py` prints no `ME_ENV` line; the log alone does not prove the variable was unset in the server environment. No per-layer hidden-state dump exists for this model (no qwen4moe forward file reads `LAIATH_DUMP_HIDDEN`), so the 2b-2 per-layer diagnostic prints only `diag first_jump_layer=none` ; per-layer numbers are diagnostics, not a gate.
- **Other evidence.** Conformance `TIER_B PASS compared=99 rejected=1 total=100 rejected_ids=87 mismatches=0`; Flash Next compare `FN-COMPARE PASS cells=32 diff=0`. The same log's `ME_2A FAIL` is the 2a verdict of the Flash Next IQ2_XS model at HEAD (`n_pass=30/32`): its thinking-off cells leak `<|im_start|>` on copy-word and miss five exact-match answers. That failure predates this work: base Flash Next fails 2a in the same way, and `FN-COMPARE ... diff=0` shows every HEAD cell equals the base record. That comparison's pass criterion therefore treats the 2a verdict as diagnostic only; it is a Flash Next quality gap, not a regression from the Qwen4-35B-A3B path; extra thinking run with the knob not exported `THINK PASS cells=6`, `CONV-SPLICE ... diff=0`; the 2c structure check passes.
- **Effort surfaces.** Chat `reasoning_effort` (top-level or `chat_template_kwargs`) reaches the template with levels `xhigh` / `high` / `low` / `off`; `off` means thinking off for the engine regime. `/v1/responses` `reasoning.effort` keeps its token-budget meaning and rejects `xhigh` and `off` (`laiath/crates/laiath-api/src/protocol/responses/schema.rs`). The OpenAI chat `thinking: "low"` is a 128-token budget (`laiath/crates/laiath-api/src/protocol/openai/schema.rs`), not the template's effort `low`. A conflicting pair (thinking on plus effort off) is rejected by the template's `raise_exception`.
- **Template-hash keyed behavior.** The effort forward, the effort-off regime and the conv-splice skip are keyed on the SHA-256 of the GGUF-embedded template (`QWEN4_35B_A3B_TEMPLATE_FINGERPRINT`). A GGUF of this model whose template bytes differ (another upload, a template fix, a `--chat-template` override) ignores `reasoning_effort` and keeps the conv splice; the engine prints one load-time line `[template] qwen4moe template hash <h> unknown: reasoning_effort ignored, conv splice on` (`laiath/crates/laiath-engine/src/state.rs`). Adding such a template means adding its hash to the gate.
- **S2 hand-off.** `effective_thinking_opt` is wired only into `handle_open`. The speculative emitters (`SpecEmitState::new`, `state.rs` MTP-Qwen/DSpark routes, and the gemma4 MTP route) still compute the thinking regime from the raw flag, so the S2 MTP stage on this model must wire the same call there. Unreachable in S1 (`mtp_embedded_loaded=0`).
- **Chat-prompt id parity limit.** Qwen4-35B-A3B chat prompt ids equal the vendor encoder's (per-segment encode) except (a) at the boundaries between parts of a multi-part text `content` list (the engine joins the parts into one data segment; the vendor encodes one segment per part), for user and tool content alike, and (b) for U+001C..U+001F at the trimmed edges of assistant content or reasoning (Python `str.strip` vs minijinja `trim`; the render text itself differs there). Sizes from the segment-golden test: `SEG-GOLDEN-IDS-DIVERGE name=multipart-user engine_ids=24 vendor_ids=25`; `name=multipart-tool engine_ids=210 vendor_ids=211`; `name=assistant-edge-x1c engine_ids=38 vendor_ids=37`.
- MTP and long context are out of S1 scope. Vision (image and video) is served on `UD-Q4_K_M` with `--mmproj`; see `docs/models/qwen4-35b-a3b/qwen4-35b-a3b.vision.md` (32 GB box memory limits; batch decode verified at 2 to 4 slots, 4 slots up to `--max-ctx` 12288 with MTP and low-memory knobs; MTP and DFlash2 speculation on image and video measured at `--max-concurrent 1`; 8 and 16 frame videos measured; catalog rows `q4v_*`). The default path is single card with no tensor parallel. An opt-in 2-card mode (`--multicard-devices 0,1`, 2 x Arc Pro B70, tensor parallel plus expert parallel, one process with one thread per card, raw Level Zero push P2P) is specified in `docs/features/multicard-tp-ep.md`; it serves this model only, is not bit-exact against single card (per-layer cosine / KL against a golden instead), and its measured results on the box are pending.

## 8. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "The invariants live in the feature doc docs/features/qwen4moe-model-support.md."
```
