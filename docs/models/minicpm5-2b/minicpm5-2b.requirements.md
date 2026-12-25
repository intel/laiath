---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# MiniCPM5-2B: Model Requirements and Support Contract (stage S1, quality)

> **Purpose**: LAIATH's support contract for MiniCPM5-2B Q4_K_M for its first stage (autoregressive quality,
> client API, long context). Upstream architecture details live on the model card:
> https://huggingface.co/openbmb/MiniCPM5-2B. Measured numbers below come from the final validation
> records of the quality stage at
> commit `7381d41a3` (all 15 cases PASS). Other documents in this folder:
> [s1-perf-optimization-knowledge.md](s1-perf-optimization-knowledge.md),
> [prefill-ffn-optimization-ideas.md](prefill-ffn-optimization-ideas.md).

## Frontmatter

```yaml
model_id: minicpm5-2b
model_name: MiniCPM5-2B (Q4_K_M)
hf_url: https://huggingface.co/openbmb/MiniCPM5-2B
last_reviewed: 2026-11-29
```

## 1. Identity

- HuggingFace page: `https://huggingface.co/openbmb/MiniCPM5-2B` (HF revision `42433e90dad95123ab87729fd7011e7110629556`, pinned in `tools/tok-conformance/models.json`).
- Canonical artifact (pinned): `MiniCPM5-2B-Q4_K_M.gguf`, GGUF `general.architecture = llama`, `tokenizer.ggml.pre = minicpm5`.
- Artifact SHA-256: `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd` (registry row `minicpm5_2b`, `tools/tok-conformance/models.json`).
- Artifact byte size and last-verified time: not recorded in the S1 records.
- Shape: 42 full-attention layers, 16 query heads / 2 KV heads, head_dim 128, dense SwiGLU on every layer, untied `output.weight`, no q/k-norm, no q gate, no MoE, no GDN, ChatML-style template with a `<function name=...>` tool-call form, vocabulary about 130K.

## 2. Loader Path

- Loader: `laiath/crates/laiath-engine-base/src/model/weights_llama.rs` (`load_llama_layer`; `load_unpermuted` undoes the GGUF q/k row permutation at load, before any SOA/repack split).
- Forward entry (peer arch `ModelArch::Llama`): `laiath/crates/laiath-engine-base/src/model/forward/llama/` (`prefill.rs::forward_llama_prefill`, `decode.rs::decode_step_llama`, `layer.rs`); the Qwen phase entry points branch to it at the top.
- Tokenizer, stop set and template: `laiath/crates/laiath-model/src/tokenizer.rs` (pre-type `minicpm5`, extra EOS `<|im_end|>` id 130073), `laiath/crates/laiath-model/src/arches.rs` (blessed template hash).
- Kernels: HD-128 GQA 16/2 prefill and decode (SDP multi-q v2 LGRF, `laiath/crates/laiath-kernels/sycl/sdp_decode_multiq_v2_lgrf.cpp`).

## 3. Supported Quantization Formats

```yaml
formats:
  - format: Q4_K_M
    code_path: laiath/crates/laiath-engine-base/src/model/weights_llama.rs::load_llama_layer
    status: DONE        # attn_q/attn_k Q4_K, per-layer Q4_K/Q6_K attn_v and ffn_down
  - format: other quants
    code_path: none
    status: PLANNED     # only the served Q4_K_M file is claimed
```

## 4. Validated Workloads

Validation is the S1 test set, not a `workloads/def` document. Cases (all PASS at `7381d41a3`):
V01 V02 V03 V04 V10 V11 V12 V16 V17 V19 V21 V22 V23 V24 V25.

| Cases | What they cover |
|---|---|
| V01, V02, V04 | registry guards against the real GGUF (render, tokenizer, special, stop set, arch row), tool registry and parser round trip, served prompt ids equal HF ids |
| V03, V10, V11 | load and greedy canary, sanity smoke (no control-token leak), thinking-default rendering |
| V12, V24 | client API bundle (thinking split, tool call round trip, streaming, `/v1/completions`), recorded tool-call captures |
| V16, V22 | per-layer parity (section 8), weight-level q/k oracle |
| V17 | LongBench-lite F1 and MCQ serving checks (section 8) |
| V21, V19 | long context at about 15K and about 120K tokens |
| V23, V25 | Qwen3.6-35B-A3B back-compat twins (greedy ids unchanged; default-config twin) |

## 5. Features Exercised

- Peer dense-llama forward path with RoPE pair layout handled by a load-time un-permute: `rope-pair-layout`.
- Per-arch extra EOS and pre-tokenizer split: `per-arch-stop-pretokenizer`.
- `/v1/completions` and chat streaming: `completions-endpoint`, `sse-streaming`.
- Tool calls (`<function name=` form) and thinking split: `tool-call-render-parse`. thinking=on (and a thinking budget) is refused for MiniCPM5-2B with the existing 400/422 capability error; thinking off/unset are unchanged. Reason: Q4_K_M greedy decoding reasons until max_tokens. The on-mode half of the earlier thinking claim is withdrawn for the 2B.
- bf16 KV cache with paged blocks; one session (`--max-concurrent 1`).
- Not exercised: MTP, speculative decode, MoE, GDN, multi-session, TurboQuant.

## 6. Status

- Status: Testing (S1 quality stage; `--max-concurrent 1` only).
- Merge PR: not yet merged.
- Final records: 15/15 cases PASS at `7381d41a3`.

## 7. Known LAIATH-Specific Limitations

1. **Run-to-run output drift (open, out of S1 scope).** 2B greedy output can differ across server loads for some prompt lengths. The oneDNN dense prefill GEMM was not bit-stable by default when this was measured (the same family as the Qwen3.6 drift); since a later fix the dense pgq primitives are deterministic by default, the Rust-side switches stay opt-in, and the 2B is not re-measured. Evidence (kernel review, model-level determinism finding): a 2466-token prompt gave the same sha in 6/6 loads; a 625-token prompt gave 4 distinct shas in 6 loads (intermittent, also without radix replay). Every HD-128 kernel is bit-exact in R2R (3/3 in two runs), so the drift is not tied to the merged kernels. Candidate levers (L1 `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1`, unmeasured on the 2B; L2 no M rounding for the llama arch, stable 4/4 on one prompt, faster; L3 oneDNN arm off, stable but about 25x slower prefill, ruled out) are listed in the kernel review follow-ups; none is scheduled in S1. Consequence: bit-identical reproduction across server restarts is not promised for this model; quality gates use cosine, top-1 and F1 thresholds, not byte equality.
2. **V16 oracle is the dequantized GGUF in fp32.** Scope decision: the bf16 HF checkpoint was rejected as the oracle for a Q4_K_M file. The comparison against HF bf16 is printed as information only (`TIER2B_HF_INFO`).
3. **MCQ gate dropped (informational).** The V17 MCQ result does not gate (a scope decision); F1 and serving checks gate.
4. One session only: `max_concurrent` is 1 in S1.
5. Decode throughput falls with context: about 50.7 tok/s at 14,846 prompt tokens (V21) and 21.89 tok/s at 121,837 prompt tokens (V19). Both are observations (`PERF_OBS`), not gates.
6. No MTP or speculative decode for this model.

## 8. Correctness Contract and Measured Results

Measured at `7381d41a3` (server: `--max-concurrent 1`, `--kv-cache-dtype bf16`, bf16 KV).

| Case | Result |
|---|---|
| V16 (tier 2b, hidden-state staircase) | Hidden-state staircase vs the fp32 dequantized-GGUF oracle: 20/20 prompts, every layer L0-L41 cosine 1.0000 (`min_layer_cosine=1.0000`, `layers_ok=20/20`, `top1_match=20/20`, strict gate 0.999 `TIER2B_STRICT ok=20/20`). Informational HF-bf16 line: top-1 match 16/20, min last-row cosine 0.8987 (not a pass input). |
| V17 (tier 2c) | LongBench-lite, 80 samples, 0 errors, overall F1 0.302 (single-doc QA 0.543, multi-doc QA 0.181, few-shot 0.305; 3 capped), empty 0, bad text 0. MCQ regression 7/12 correct (informational, 12 clean rows, 0 engine errors). |
| V19 (120K-token context) | About 120K-token prompt (121,837 tokens), needle hits 3/3, 512 decode tokens, no control markers, KV bytes 5,659,164,672 equal expected; decode 21.89 tok/s. |
| V21 | About 15K-token prompt (14,846 tokens), needles at 3 depths; decode about 50.7 tok/s (50.57 to 50.72 over three records). |
| V01-V25 | 15/15 PASS (list in section 4). |

```yaml
correctness_claims:
  - id: rope-pair-unpermute
    type: loader_invariant
    claim: "attn_q and attn_k rows are un-permuted from the GGUF adjacent-pair order to HF half-split order at load, so NEOX RoPE matches the HF layout."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/weights_llama.rs
    expected_tests:
      - "weight-level oracle check with a raw-order negative control; per-layer cosine check against the oracle"
    failure_mode: "attention scores wrong from layer 0; per-layer cosine to the oracle drops below 0.999"
    owner_lens: models
  - id: stop-at-im-end
    type: forward_invariant
    claim: "Generation stops at <|im_end|> (130073) as an extra EOS beside GGUF eos 1."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-model/src/tokenizer.rs
    expected_tests:
      - "stop-token check: generation ends at <|im_end|>; end-of-turn serving check"
    failure_mode: "runaway generation past the end of turn"
    owner_lens: models
```

## 9. S1 perf

Platform: Intel Arc Pro B65 (Linux), MiniCPM5-2B-Q4_K_M, server `--max-concurrent 1 --max-ctx 16384 --pool-blocks 264 --kv-cache-dtype bf16` (ctx 131072 case: `--max-ctx 131072`). Measured at `2937edf9c` with `LAIATH_PREFILL_CHUNK_SIZE=4096 LAIATH_KV_TIERS=1`. Bounds come from a roofline basis of sustained read 572.75 GB/s and 98.298 TFLOPS XMX; the minimum is 60 percent of the bound.

| Metric | Measured | Bound | 60% minimum | % of bound |
|---|---|---|---|---|
| decode (ctx 1024, 256 new tokens) | 177.11 tok/s | 395.05 | 237.03 | 44.8 |
| prefill (8145-token prompt) | 9,936.51 tok/s | 21,851.81 | 13,111.09 | 45.5 |
| decode_ctx131072 (128,533-token prompt, 256 new tokens) | 58.92 tok/s | 81.32 | 48.79 | 72.5 |

Measurement definition: each value is the median of three timed requests after a warm-up. Decode is tokens per second over the decode window of a 1015-token prompt; prefill is prompt tokens divided by time to first token for an 8145-token prompt with `max_tokens=1`.

Shortfall: decode (ctx 1024) is 1.34x short of the 60 percent minimum and prefill is 1.32x short; decode_ctx131072 meets its target.

How the numbers moved across S1 (prefill at 8145 tokens / decode at ctx 1024): 6,912 / 73.1 tok/s at `3eb496fbe`; 7,773 at `2914572c5` (chunk scratch retained between requests, about +1 GB GPU memory held); 8,023 at `75849cd78` (parallel embedding lookup, concurrent tokenize); 9,074 / 72.7 at `0740452f7` (group-8 f32-accumulate prefill SDP route, default on, `LAIATH_LLAMA_PREFILL_G8=0` opts out; greedy output can differ from the previous route at near-tie positions); 116.75 decode at `3f4e5270b` (product queues no longer enable profiling by default; `LAIATH_QUEUE_PROFILING=1` restores it); 156.74 decode at `20e5b4510`; 177.11 decode / 9,936.51 prefill at `2937edf9c` (Q4_K decode GEMV v2, fused Q/K/V projection on decode, split-K lm_head Q6_K row). The lm_head change is a floating-point reorder: golden token text is unchanged on the two checked prompts and logprob differences stay below 6e-6. The quality cases V16, V19 and V21 were not re-run after these perf changes. The commit ids named here come from the branch before a rebase and are labels of measurement points, not references into the public history.

GPU frequency was at the 2400 MHz maximum in every timed window with no throttling, so none of these numbers is clock-limited. Prefill chunk 512 is 21.2 percent slower than chunk 4096 for the 8145-token prompt, and its greedy text differs for 4 of 8 prompts (different GEMM M buckets).

Where the time goes:
- Decode at ctx 1024 is host-submit bound: 717 kernel launches per token at about 16-17 us each is 12.3 ms of a 13.8 ms token (measured before the dequant index-math change), while device time is 8.2 ms. Faster decode kernels do not move wall time until launches per token drop.
- Prefill: bf16 GEMMs run at 88-90 percent of the XMX peak; attention SDP is about a third of kernel time. The Q4_K/Q6_K/Q5_K/Q5_1 dequant-to-bf16 kernels were limited by a 64-bit index divide, not by memory (Q4_K 6144x2048: 249 us to 65 us per call after the 32-bit index fix, bit-identical); see `prefill-ffn-optimization-ideas.md` for the remaining FFN ideas.

Perf changes landed in S1: Q4_K ESIMD GEMV for the decode shapes, token-blocked decode SDP for the 16/2/128 shape, SDP bf16 output fed straight into the O projection, 32-bit index math in the dense dequant kernels.

Last PASS records of the quality cases V16 (`TIER2B PASS`), V19 and V21 (`LONGCTX PASS`) predate the perf commits above.
