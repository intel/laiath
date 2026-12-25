# LAIATH Qwen3.5-35B-A3B Model Internals Skill

Hardware-verified knowledge of the Qwen3.5-35B-A3B model architecture, learned through debugging the GGUF forward pass against PyTorch reference.

---

## Model Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Hidden size | 2048 | GGUF metadata |
| Layers | 40 (30 GDN + 10 FA) | GGUF layer_types |
| Vocab | 248,320 | GGUF metadata |
| Attention heads (Q) | 16 | config |
| KV heads | 2 | config |
| Head dim | 256 | config (NOT hidden/n_heads) |
| GDN key heads | 16 | linear_num_key_heads |
| GDN value heads | 32 | linear_num_value_heads |
| GDN key/value dim | 128 | linear_key/value_head_dim |
| Experts | 256 | num_experts |
| Active experts | 8 (top-8) | num_experts_per_tok |
| Expert FFN dim | 512 | moe_intermediate_size |
| Shared expert FFN dim | 512 | shared_expert_intermediate_size |
| RoPE theta | 10,000,000 | rope_theta |
| Partial rotary factor | 0.25 | → 64/256 dims rotated |
| Context window | 262,144 (256K) | max_position_embeddings |

---

## Layer Types

```
Pattern: [GDN, GDN, GDN, FA, GDN, GDN, GDN, FA, ...] × 5
  FA layers: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39
  GDN layers: all others (0-2, 4-6, 8-10, ...)
```

---

## GDN (Gated DeltaNet) Layer Forward

```
hidden[2048]
  → attn_qkv proj (Q8_0 [2048, 8192]) → qkv[8192]
  → conv1d (k=4, depthwise) → silu activation
  → split: Q[16,128], K[16,128], V[32,128]
  → L2Norm(Q), L2Norm(K)
  → expand Q/K heads (16 → 32, matching V interleave pattern)
  → GDN recurrence: gate decay + delta rule + query
      g = ssm_a * softplus(alpha + dt_bias)  [log-space]
      beta = sigmoid(beta_raw)
      state *= exp(g); kv = k@state; delta = (v - kv)*beta; state += k⊗delta; out = q@state/sqrt(128)
  → RMSNormGated(out, z_gate) [ssm_norm, NO +1 on weight]
  → out_proj (Q8_0 [4096, 2048])
  + residual
```

### GDN Gotchas (bugs found)
- **V head interleaving**: GGUF stores 32 V heads as [even, odd] = [0,2,4,...,30,1,3,...,31]
- **Q/K heads NOT interleaved** (only V)
- **ssm_a** stores `-exp(A_log)`, not `A_log` itself
- **ssm_norm** uses plain RMSNorm (weight only), NOT `(1+weight)` convention
- **L2Norm inside recurrence**: the chunk_gated_delta_rule function internally L2-normalizes Q and K

---

## FA (Full Attention) Layer Forward

```
hidden[2048]
  → q_proj (Q8_0 [2048, 8192]) → interleaved [query(256), gate(256)] × 16 heads
  → k_proj (Q8_0 [2048, 512]) → K[2, 256]
  → v_proj (Q8_0 [2048, 512]) → V[2, 256]
  → RMSNorm(Q), RMSNorm(K) [attn_q_norm, attn_k_norm, +1 convention]
  → RoPE NeoX (θ=1e7, partial=0.25, only first 64 dims)
  → GQA SDPA (16 Q heads, 2 KV heads, causal)
  → output * sigmoid(gate)
  → o_proj (Q8_0 [4096, 2048])
  + residual
```

### FA Gotchas
- **Gate interleaving**: q_proj[8192] is NOT [query:4096, gate:4096] but per-head interleaved: reshape(16, 2, 256) → [:,0,:] = query, [:,1,:] = gate
- **RoPE applies to first 64/256 dims** only (partial_rotary_factor=0.25)
- **Q/K norms use (1+weight)** convention (from GGUF with baked +1)

---

## MoE FFN (All Layers)

```
normed_hidden[2048]
  → F32 router [2048, 256] → top-8 softmax → weights[8], indices[8]
  → For 8 selected experts:
      gate_proj (Q4_K [2048, 512]) → gate[512]
      up_proj (Q4_K [2048, 512]) → up[512]
      SwiGLU(gate, up) → act[512]
      down_proj (Q5_K [512, 2048]) → expert_out[2048]
      accumulate: weighted_sum += weight_i * expert_out_i
  → Shared expert:
      gate_shexp (Q8_0 [2048, 512]) + up_shexp (Q8_0) → SwiGLU → down_shexp (Q8_0) → shared[2048]
      shared_gate = sigmoid(gate_inp_shexp · x)
      shared_out = shared * shared_gate
  → output = weighted_sum + shared_out
  + residual
```

---

## RMSNorm Convention

**Two different conventions in this model**:

| Module | Weight convention | Kernel formula |
|--------|-----------------|----------------|
| `attn_norm`, `post_attention_norm`, `output_norm`, `attn_q_norm`, `attn_k_norm` | GGUF bakes +1 into weight | `dst = x * weight / rms` |
| `ssm_norm` (GDN gated norm) | Raw weight (no +1) | `dst = x * weight / rms` (same kernel, but weight semantics differ) |

The SYCL kernel uses `x * weight / rms` for all — the +1 is already in the GGUF data for standard norms.

---

## GGUF Tensor Names

### GDN Layer (blk.0)
```
blk.0.attn_norm.weight       F32 [2048]        — pre-attention RMSNorm
blk.0.attn_qkv.weight        Q8_0 [2048, 8192] — joint QKV projection
blk.0.attn_gate.weight       Q8_0 [2048, 4096] — z gate projection
blk.0.ssm_alpha.weight       Q8_0 [2048, 32]   — gate alpha projection
blk.0.ssm_beta.weight        Q8_0 [2048, 32]   — beta projection
blk.0.ssm_a                  F32 [32]           — -exp(A_log) per head
blk.0.ssm_dt.bias            F32 [32]           — dt bias per head
blk.0.ssm_conv1d.weight      F32 [4, 8192]     — causal convolution
blk.0.ssm_norm.weight        F32 [128]          — gated norm weight
blk.0.ssm_out.weight         Q8_0 [4096, 2048]  — output projection
blk.0.post_attention_norm.weight  F32 [2048]     — pre-MoE RMSNorm
blk.0.ffn_gate_inp.weight    F32 [2048, 256]    — MoE router
blk.0.ffn_gate_exps.weight   Q4_K [2048, 512, 256] — 256 expert gate
blk.0.ffn_up_exps.weight     Q4_K [...]         — 256 expert up
blk.0.ffn_down_exps.weight   Q5_K [512, 2048, 256] — 256 expert down
blk.0.ffn_gate_shexp.weight  Q8_0 [2048, 512]   — shared expert gate
blk.0.ffn_up_shexp.weight    Q8_0 [2048, 512]
blk.0.ffn_down_shexp.weight  Q8_0 [512, 2048]
blk.0.ffn_gate_inp_shexp.weight  F32 [2048]     — shared expert gate
```

### FA Layer (blk.3)
```
blk.3.attn_q.weight          Q8_0 [2048, 8192]  — Q + gate interleaved
blk.3.attn_k.weight          Q8_0 [2048, 512]
blk.3.attn_v.weight          Q8_0 [2048, 512]
blk.3.attn_output.weight     Q8_0 [4096, 2048]  — output projection
blk.3.attn_q_norm.weight     F32 [256]
blk.3.attn_k_norm.weight     F32 [256]
(same MoE tensors as GDN layers)
```

---

## Tokenizer

- Type: GPT-2 byte-level BPE (from GGUF `tokenizer.ggml.model = "gpt2"`)
- Vocab: 248,320 tokens, 247,587 merge rules
- Chat template: Qwen3.5 format `<|im_start|>{role}\n{content}<|im_end|>\n`
- Thinking control: `enable_thinking=false` injects `<think>\n\n</think>\n`
- EOS: token 248046 (`<|im_end|>`)
