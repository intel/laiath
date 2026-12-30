---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Muse-Glimmer 1.5 30B (IQ3_XXS GGUF, arch tag `muse-glimmer`, engine arch `MuseGlimmer`) Requirements

## Frontmatter

```yaml
model_id: muse-glimmer-1.5-30b
model_name: Muse-Glimmer 1.5 30B (IQ3_XXS, engine arch MuseGlimmer)
hf_url: unverified (BF16 reference read from a local directory, upstream URL not recorded)
last_reviewed: 2026-12-26
```

Source of every measured number below: the stage-1 quality task run logs under
`.laiath/tasks/12-25-muse-glimmer-b70-enable-s1-quality/runs/` (enable commit `5337185d5`). The 2b-2 and graph-parity
runs ran at commit `0e5ace74b`; every other run cited here ran at commit `9a36134ac` (each log's `STAMP-CHECK` line). The
only change between those two commits is the HF reference harness (`workloads/modelenable/me_hf_ref.py` and its test),
so the engine code is the same for all runs.
Those paths are untracked, so each number is also stated in the text. Anything not read from a log in this authoring
pass is marked unverified.

## 1. Identity

- Artifact: `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf`, 11,285,113,248 bytes, sha256
  `f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98` (from the task intake record).
- BF16 reference: 12 safetensors shards (59,553,253,376 data bytes) with `config.json` and tokenizer, read from a
  local directory (`D:/Muse-Glimmer-1.5-30B` on the dev box) by the HF reference harness.
- Dims (GGUF header): 52 layers, hidden 6656, FFN 19968, 32 query / 2 KV heads, head dim 128 (GQA 16:1), vocab 202048
  (untied `token_embd` / `output`), `context_length` 1,048,576. KV per block is 3,407,872 bytes (server log
  `[kv_pool] block_bytes=3407872`).
- Layer pattern: 52 layers, all attention plus dense SiLU-gated FFN (no MoE, no recurrent layers). 13 global layers at
  indices 3, 7, ..., 51 (no RoPE, full causal attention); the other 39 use sliding-window attention (window 2048,
  RoPE neox, theta `rope.freq_base_swa` 500000).
- Per-layer ops (`laiath/crates/laiath-engine-base/src/model/forward/muse_glimmer/layer.rs`): attention norm, q / k /
  v / gate projections, per-head q and k RMS norm, RoPE on sliding layers only, GQA attention at scale
  `1/sqrt(head_dim)`, `ctx * sigmoid(gate)`, `attn_output`, post-attention norm (eps 1e-8) added to the residual, FFN
  norm, SwiGLU, post-FFW norm added to the residual. Before layer 0 the embedding rows get a weightless RMS norm
  (host side). The head is `output_norm`, `output`, then `logit_scale` (0.1961, about 1/sqrt(26)) first and the
  softcap `20 * tanh(x / 20)` second (`muse_glimmer_logits_head`).
- Dtypes (731 tensors): IQ3_XXS (ggml type 18, 98 bytes per 256 weights) for q, gate, output and the three FFN
  matrices (312 tensors), Q8_0 for k and v (104), Q4_K for `token_embd` and `output` (2), F32 for norms (313).
- Stop ids: 200001 (`<|end_of_text|>`) and 200008 (`<|eot|>`), from the model manifest
  `workloads/modelenable/manifests/muse_glimmer_30b.json`.
- Thinking: the embedded chat template renders `Reasoning strength: N.` from `reasoning_effort` (low 8, medium 32,
  high 256, xhigh 512); default xhigh, so thinking is on by default; an unknown value is an error (HTTP 400).
- Stage max context: **32768** (the GGUF declares 1,048,576; stage 1 serves up to 32768).
- Tokenizer: `gpt2` model with pre-tokenizer `inkling2`, 202048 tokens.

## 2. Loader Path

- Arch discriminator: `ModelArch::from_arch_str("muse-glimmer")` in `laiath/crates/laiath-engine-base/src/model/config.rs`;
  sub-config `MuseGlimmerConfig` (sliding window, per-layer global flag, sliding RoPE base, logit scale, softcap, norm
  eps values).
- Weights: `laiath/crates/laiath-engine-base/src/model/weights_muse_glimmer.rs` (14 per-layer tensors, 3 global); the q
  and k projection rows are un-permuted at load (the converter used the adjacent-pair RoPE row order).
- Forward: `laiath/crates/laiath-engine-base/src/model/forward/muse_glimmer/` (`layer.rs`, `decode.rs`, `prefill.rs`).
  Batched decode and MTP are not served (DFlash2 solo spec has its own entry, `verify.rs`, section 7): `muse_glimmer_capability_error` returns a capability error and never
  falls through to the Qwen path.
- Kernels: `laiath_dequant_matvec_iq3_xxs` in `laiath/crates/laiath-kernels/sycl/dequant_matvec_iq.cpp` (binding in
  `laiath/crates/laiath-kernels/src/dequant_iq.rs`); the prefill GEMM stages bf16 through the IQ dequant launch and
  oneDNN; tests at the model shapes in `laiath/crates/laiath-kernels/tests/pytorch_reference_test.rs` and
  `laiath/crates/laiath-kernels/tests/gpu_r2r_determinism_test.rs`.
- Tool calls: the `to=<recipient>` header parser in `laiath/crates/laiath-api/src/tool_parser/recipient_header.rs`.
- Arch tables: `laiath/crates/laiath-model/src/arches.rs` (supported arches, tools and thinking flags).

## 3. GGUF quirks the loader handles

```yaml
quirks:
  - layer_norms: "every per-layer norm weight in the GGUF already equals the BF16 value plus 1; used as stored"
  - output_norm: "equals the BF16 value with no +1; used as stored (no +1 applied anywhere)"
  - qk_norm: "attn_q_norm (all 3.87) and attn_k_norm (all 1.0) are synthesised by the converter, absent from the BF16 checkpoint; loaded as stored, no engine constant"
  - post_norm_eps: "the BF16 config carries 1e-8 for the post-attention / post-FFW norms; the GGUF has one epsilon (1e-5), so the engine uses its own post-norm constant"
  - global_rope: "BF16 config gives theta 0 on global layers while the GGUF gives rope.freq_base 500000; global layers are treated as NoPE and never read rope.freq_base"
  - file_type: "general.file_type is 14 (Q4_K_S) and general.name / description describe the Q4_K source; stale, 312 of 731 tensors are IQ3_XXS"
  - logit_scale: "muse-glimmer.logit_scale is a new key read by the engine"
```

## 4. Supported Quantization Formats

```yaml
formats:
  - format: IQ3_XXS
    code_path: laiath/crates/laiath-kernels/sycl/dequant_matvec_iq.cpp::laiath_dequant_matvec_iq3_xxs
    status: DONE
  - format: Q8_0
    code_path: shared Q8_0 matvec path
    status: DONE
  - format: Q4_K
    code_path: shared Q4_K embedding lookup and output matvec
    status: DONE
```

## 5. Served capabilities (stage 1)

Single session, no MTP, no batched decode, no verify; radix cache and cascade attention are off for this arch (the
replay run's capability line reads `arch=muse-glimmer radix=off cascade=off`).

| capability | status | evidence |
|---|---|---|
| ar_decode | served | 2a smoke (`runs/MG07-20261225T122059Z.log`): 32 of 32 cells pass, expected answers 16/16, two greedy runs byte-equal 16/16, markers 0, loops 0, stop ids 32/32 |
| thinking | served | (`runs/MG13-20261225T130402Z.log`) default effort renders `Reasoning strength: 512.`, effort low renders 8, an invalid effort returns 400, thinking off gives zero reasoning chars, the reasoning split is a partition of the raw output |
| tool_calling | served | tool turn returns `finish_reason=tool_calls` with `get_weather` arguments `{"city":"Oslo"}` (`runs/MG10-20261225T130643Z.log`); the chat-template gpu-smoke row passes (1 passed, `runs/MG12-20261225T131109Z.log`) |
| logprobs | served | (`runs/MG10-20261225T130643Z.log`) max logit magnitude 19.32 (under the softcap 20), max log-prob difference 2.147e-05 |
| streaming | served | stream output equals the non-stream response at 8K |
| completions_api | served | completions stop case passes at 8K |
| long_context | served to 32768 | needle retrieval below |

## 6. Measured quality (all at the stage-1 code, all PASS)

- **2b-1 self-consistency** (decode vs prefill vs chunked prefill with chunk 64; 16 prompts, 256 positions, 0 drifted).
  Run log `runs/MG09-20261225T123055Z.log`. The chunked-vs-whole prefill pair: kl_mean 2.78059e-05 (bound 0.002),
  kl_max 0.000593313 (bound 0.1), top-1 1.000000. The two decode pairs: kl_mean 2.68985e-05 and 2.70664e-05 (bound
  0.01), kl_max 0.000543903 and 0.000429148, top-1 0.996094. All 2b-1 bounds are proxies: the kl_mean bounds are taken
  from the sglang `kl_divergence_kit.py` bound order (used there for another architecture), and the kl_max bound is ten
  times the decode-pair mean bound, with no published per-position maximum for this arch.
- **2b-2 IQ3_XXS vs BF16 HF reference** (teacher-forced, 17 sequences, 272 positions, full-vocabulary KL). Run log
  `runs/MG17-20261225T160300Z.log`: kl_mean 0.0188569 (bound 0.37), kl_p99 0.238673 (bound 1.85), top-1 0.981618 (267 of 272; the gate is
  a one-sided binomial test against an expected top-1 of 0.843 at alpha 0.01, which needs at least 215 of 272; the
  logged lower bound lo95 0.957698 is above the report-only bound 0.74), perplexity ratio 1.01319 (bound 1.32, 255 positions). Past-window
  region (positions beyond the 2048 window, where the NoPE globals matter): 16 positions, kl_mean 0.00564712, kl_p99
  0.0599019, top-1 1.000000. The bounds are proxies transferred from a Llama 3 8B IQ3_XXS scoreboard in the
  llama.cpp perplexity README (each bound line in the log names its source); none is a published bound for this model.
- **Graph parity** (engine vs the same HF graph over dequantized GGUF weights, isolating the kernels from quantization
  error). Run log `runs/MG18-20261225T161724Z.log`: kl_mean 1.12987e-05, kl_p99 0.000185, top-1 0.996324 with lo95
  0.979472, perplexity ratio 0.99995; past-window region kl_mean 7.09145e-07, kl_p99 3.91505e-06, top-1 1.000000.
  Its bounds (kl_mean 0.02, kl_p99 0.2, lo95 0.9, perplexity ratio 1.03) are proxy tolerances set above the published
  BF16-vs-FP16 noise floor in the llama.cpp perplexity README, not per-model bounds.
- **Tier B conformance** (served prompt ids over the tool corpus equal the reference ids): 68 posted, 68 compared, 0
  mismatched (`runs/MG08-20261225T122546Z.log`).
- **2c at 8K** (`runs/MG10-20261225T130643Z.log`): continuation key retrieval at depths 0.1, 0.5 and 0.9 with prompt 8376
  tokens found the needle `CARRIERS-2033-EXACTLY`; tool_call, stream equality, completions and logprobs cases ok.
- **2c at the stage max** (`runs/MG11-20261225T132157Z.log`): prompt 32439 tokens, needle found at depths 0.1, 0.5 and
  0.9, markers 0, loops 0.
- **Long session** (`runs/MG15-20261225T132636Z.log`): one session with a 31232-token shared prefix and three
  sequential 1024-token generations (prompts 31424, 31428, 31428 tokens), key present, markers 0, loops 0.
- **Replay** (`runs/MG14-20261225T131248Z.log`): chat (3 turns), tool (4 turns) and thinking (2 turns) transcripts
  replayed with full history, all ok with no run-on.
- Thinking cells (`runs/MG13-20261225T130402Z.log`): default reasoning 1211 chars at strength 512, effort low strength
  8, invalid effort status 400, thinking off 0 reasoning chars.

## 7. Validated Workloads

- `workloads/def/wl-11-128k-3session-q4km.md`, stage-1 form (one session at the stage max context instead of three 128K sessions): passes, see the long-session line above.
- Per-workload status cells live in the workload docs under `workloads/def/`; none is claimed here beyond the line above.

## 8. Features Exercised

- IQ-family weight loading (IQ3_XXS added): `quant-iq-family` in `docs/features/feature-registry.yaml`.
- Sliding-window attention plus NoPE global attention, output gate, sandwich norms, logit scale then softcap.
- Tool calling through recipient headers (`recipient_header.rs`); thinking through `reasoning_effort`.

## 9. Known limits (stage 1)

- Max context 32768 (declared 1,048,576); the drafter model, the vision projector and the Q4_K sibling are not served.
- No radix cache, no cascade attention, no MTP, one session (`--max-concurrent 1`); radix is a later stage.
- The 2b bounds are proxies (section 6), not published per-model bounds.
- The BF16 reference logits were computed on the dev box from the BF16 shards, not on the GPU box; the engine's logits
  dump and the reference logits are compared offline.

## 10. Status

- Status: Testing (stage-1 quality validated on B70; not merged).
- Merge PR: none yet.
- First E2E pass run: `runs/MG07-20261225T122059Z.log` (2a smoke) on 2026-12-25T12:20:59Z.

## 11. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Sections 1-9 fully specify the support contract; no additional invariants."
```

## 7. Speculative decoding (DFlash2 solo, layer spec stage)

- Capability: DFlash2 speculative decoding, solo only (batched spec is a later stage). Drafter file: a DFlash2 GGUF for this target with block size 2..16 (the draft runs the full block), loaded with the draft argument at server start.
- Verify: `laiath/crates/laiath-engine-base/src/model/forward/muse_glimmer/verify.rs` runs the 52 layers on m rows (m = verify width, 2..block size, default 3, env `LAIATH_DFLASH2_VERIFY_WIDTH`) through muse-only verify kernel entries. Row r depends only on row r's input, never on m or the other rows. IQ3_XXS ops are bit-equal to the m=1 decode entries for every m 1..16; Q8_0 K and V reuse the existing m-row entry; the Q4_K lm_head entry matches the AR kernel within 1e-5 of the largest AR value per vector; attention rows are bit-equal to AR decode at every position: up to 8192 keys AR uses the decode entry (bit-equal to the verify row), past 8192 keys AR decode itself calls the verify attention entry at m = 1. There are two verify attention entries, the decode-compatible entry and the shared-K/V rows entry (all m rows share the K/V of a chunk); both are bit-equal per row to each other and to AR decode. Past 8192 keys the AR numerics changed from the shared paged `v2_lgrf` kernel to the verify entry (checked against an f64 reference, cosine >= 0.9999 and relative max error <= 2e-3, and against the old path within 5e-2 relative; tested to 65536 positions).
- Route: a request uses spec only when it is greedy, has no grammar, no logprobs, no images, no force-scheduler input (priority scheduling, DropKV, the DFlash2 force-scheduler env, radix) and is the only active request. Otherwise it runs on plain AR with the reason in the `MG-SPEC-ROUTE` line (`sampling`, `grammar`, `logprobs`, `scheduler`, `concurrent`, ...). Stop strings stay on the spec route (cut API-side as on AR).
- A declined verify kernel does not fail the request: it continues on plain AR from the committed position with one `MG-SPEC-DECLINED` line.
- Details and log lines: `docs/features/dflash-speculative-decoding.md` section 14.
