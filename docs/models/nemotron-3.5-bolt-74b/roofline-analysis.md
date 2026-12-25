---
lifecycle: DRAFT
authority_policy: OBSERVED_BEHAVIOR
type: report
---
# Nemotron-3.5-Bolt-74B-A9B-24GB roofline model info (decode, batch 1)

Purpose: the hand-written `roofline-model-info` block that the roofline calculation script (`.laiath/scripts/roofline_basis.py --model-info`) reads. This document is a draft. Every figure below is derived from the GGUF tensor table
(`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`, 22018326528 B, arch `nemotron_h_moe`, 843 tensors) and
the model's KV block and Mamba slot sizes. It is an
estimate, not a measurement: the block carries `approx: true`.

## Model shape (from GGUF metadata)
- 88 layers = 40 Mamba2 (M) + 40 latent MoE (E) + 8 attention (A); hidden 4096; vocab 131072.
- MoE: top-9 routed of 240..496 experts per layer + 1 shared expert (ff 5376), non-gated up/down MLP, latent width 1024,
  routed ff 1536..2560 per layer.
- Attention: 32 heads, 2 KV heads, head_dim 128.
- Types: IQ2_XXS (experts, shared expert), NVFP4 (Mamba `ssm_in`/`ssm_out`), Q8_0 (attention, latent, lm head), F32 (router, norms, scan params).

## Weight bytes per decoded token (active experts only)
Bytes per element: IQ2_XXS 66/256 = 0.2578 B (2.0625 bpw), Q8_0 34/32 = 1.0625 B, NVFP4 0.5625 B (4.5 bpw; check: `ssm_in`
40 x 4096 x 18560 elements x 0.5625 = 1710489600 B, equals the tensor bytes), F32 4 B. For a routed-expert tensor of shape
[.., .., E] the bytes read per token are 9/E of the tensor (top-9); every other tensor is read in full; `token_embd` reads one row.

| group | active bytes / token |
|---|---|
| `ssm_in` NVFP4 (40 layers) | 1710489600 |
| `ssm_out` NVFP4 (40 layers) | 754974720 |
| `output.weight` Q8_0 (lm head) | 570425344 |
| shared expert up + down IQ2_XXS (40 layers) | 454164480 |
| router `ffn_gate_inp` F32 (40 layers, all E columns) | 226492416 |
| routed experts up + down IQ2_XXS (9 of E per layer) | 436727808 |
| latent down + up Q8_0 | 356515840 |
| attention q/k/v/o Q8_0 (8 layers) | 303038464 |
| conv1d 8192000, norms 2768896, router bias 55296, scan params 61440, embed row 4352, scales 320 | 11082304 |

Sum of the group rows: 1710489600 + 754974720 + 570425344 + 454164480 + 226492416 + 436727808 + 356515840 + 303038464
+ 11082304 = **4823910976** B, equal to the per-tensor sum from the tensor table (about 4.82 GB per token of the 22.0 GB file).

## FLOPs per token
Matmul flops = 2 x (elements of every 2-D weight read per token), with routed experts counted 9 of E: 18109714432, about 18.1 GFLOP
(the lm head alone is 2 x 4096 x 131072 = 1.07 GFLOP). Attention score/value flops (8 layers x 32 heads x 128 x 2 x 2 x ctx)
and the Mamba2 scan are not included: the scan is O(state) per token (128 heads x 64 x 128 state, a few tens of MFLOP) and the
attention term is 0.13 MFLOP per context position. These omissions are why `approx` is true.

## KV and recurrent-state bytes per decoded token at context ctx
- Attention KV (fp16, 8 attn layers x 2 KV heads x 128 x K+V x 2 B) = 8192 B per context position. Cross-check: a KV block of 64 positions is 64 x 8192 B = 524288 B.
- Mamba2 recurrent state: per layer conv (3 x 10240 x 4 B = 122880 B) + ssm (128 x 64 x 128 x 4 B = 4194304 B) = 4317184 B,
  x 40 layers = 172687360 B. It is read each decoded token; the write-back is not counted.
- `kv_bytes_per_token[ctx]` = 8192 x ctx + 172687360, so it has a large constant term and a small slope. Examples: ctx 8192 gives 239796224.

## Decode bound formula
`decode_bound_tok_s = bandwidth_Bps / (weight_bytes_per_token + kv_bytes_per_token(ctx))`. At 100 GB/s and ctx 8192 this is
1e11 / (4823910976 + 239796224) = 19.7 tok/s as an illustration only; the real bound comes from the confirmed platform profile.

```roofline-model-info
{
  "weight_bytes_per_token": 4823910976,
  "flops_per_token": 18109714432,
  "kv_bytes_per_token": {
    "512": 176881664,
    "2048": 189464576,
    "8192": 239796224,
    "32768": 441122816,
    "131072": 1246429184
  },
  "approx": true
}
```
