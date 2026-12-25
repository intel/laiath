# LAIATH GGUF Forward Pass Skill

End-to-end inference implementation: GGUF model file → tokenize → GPU forward → logits → text.

---

## Architecture

```
User text
  → Tokenizer (BPE encode)
  → Token IDs [seq_len]
  → Embedding lookup (Q8_0 dequant from GGUF)
  → 40 Transformer layers:
      For each layer:
        hidden → RMSNorm → Attention (GDN or FA) → + residual
        hidden → RMSNorm → MoE FFN → + residual
  → Final RMSNorm
  → LM head (Q6_K dequant-matvec → logits[248320])
  → argmax → next token
  → Tokenizer (BPE decode)
  → Output text
```

---

## Key Files

| File | Purpose |
|------|---------|
| `model/gguf.rs` | GGUF v3 parser (733 tensors, 52 metadata) |
| `model/tokenizer.rs` | BPE tokenizer + chat template |
| `model/weights.rs` | Weight loading: global + per-layer + resident |
| `model/forward.rs` | Forward pass: prefill() + decode_step() |
| `model/generate.rs` | Generation loop: greedy decode |
| `cache/mod.rs` | KV cache: Session + BlockPool + HybridCoordinator |
| `kernels/sycl/*.cpp` | All GPU kernels |

---

## Forward Pass Modes

### prefill(weights, prompt_ids, session, gpu) → logits
- Processes all prompt tokens at once
- Fills KV cache for FA layers
- Fills GDN recurrent state for all 30 GDN layers
- Returns logits for the last token

### decode_step(weights, token_id, session, gpu) → logits
- Processes single new token
- Reads KV cache (FA) / recurrent state (GDN) from session
- Updates cache/state with new token's K/V / state update
- Returns logits for next token prediction

### generate_cached(weights, tokenizer, prompt_ids, config, gpu) → token_ids
- prefill → first token
- Loop: decode_step → next token until EOS or max_tokens

---

## Layer Dispatch

```rust
for il in 0..weights.n_layers {
    let layer = if weights.is_layer_resident(il) {
        &weights.layers[il]           // zero-copy from shared memory
    } else {
        owned = weights.load_layer(il, gpu)?;  // memcpy from CPU cache
        &owned
    };

    // Attention norm
    laiath_rms_norm(hidden, layer.attn_norm, scratch, ...);

    // Attention (GDN or FA)
    match layer.layer_type {
        Gdn => gdn_forward(scratch, layer, session, buf, gpu)?,
        FullAttention => fa_forward(scratch, layer, session, buf, gpu, il, positions)?,
    };

    // Residual
    laiath_add(hidden, attn_out, hidden, ...);

    // FFN norm + MoE
    laiath_rms_norm(hidden, layer.post_attention_norm, scratch2, ...);
    moe_forward(scratch2, layer, buf, gpu)?;
    laiath_add(hidden, moe_out, hidden, ...);
}
```

---

## Scratch Buffer Management

All GPU intermediate buffers pre-allocated at startup:

```rust
struct ScratchBuffers {
    hidden: DeviceBuffer<f32>,        // [seq, 2048]
    scratch: DeviceBuffer<f32>,       // [seq, 2048] for norm output
    scratch2: DeviceBuffer<f32>,      // [seq, 2048] for FFN norm
    qkv_out: DeviceBuffer<f32>,      // [seq, 8192] for GDN QKV
    // ... more buffers for attention, MoE, etc.
    expert_gate: DeviceBuffer<f32>,   // [8×512] batched expert gate
    expert_up: DeviceBuffer<f32>,     // [8×512] batched expert up
    expert_down: DeviceBuffer<f32>,   // [8×2048] batched expert down
    expert_offsets: DeviceBuffer<i64>, // [8] byte offsets for batched matvec
}
```

---

## Embedding Lookup

Token embeddings are Q8_0, Q4_0 or Q4_K in the GGUFs `embed_lookup` accepts
(`laiath/crates/laiath-engine-base/src/model/utils.rs`: dtype 8, 2 and 12; any
other `token_embd` dtype, for example Q6_K = 14, fails the first chat request
with `unsupported token_embd dtype`). The Q8_0 case dequantizes on CPU:

```rust
let blocks_per_row = hidden_size / 32;  // Q8_0: 32 elements/block
let bytes_per_row = blocks_per_row * 34; // Q8_0: 34 bytes/block

for (t, &id) in input_ids.iter().enumerate() {
    let row_offset = (id as usize) * bytes_per_row;
    let row_bytes = &embd_data[row_offset..row_offset + bytes_per_row];
    // Dequantize Q8_0 blocks to f32
    for b in 0..blocks_per_row {
        dequantize_q8_0(&row_bytes[b*34..(b+1)*34], &mut hidden[t*hidden..]);
    }
}
```

---

## MoE Token-Level Processing

MoE processes tokens independently (each may route to different experts):

```rust
for t in 0..seq_len {
    // CPU router: F32 gate_inp × hidden → logits[256] → top-8 softmax
    let (indices, weights) = top_k_softmax(&logits, 8);

    // Batched GPU: all 8 experts' gate/up in one kernel launch
    upload_expert_offsets(indices, &mut buf.expert_offsets);
    batched_q4_k(gate_exps, token, expert_gate, offsets, 8, 512, 2048);
    batched_q4_k(up_exps, token, expert_up, offsets, 8, 512, 2048);
    swiglu(expert_gate, expert_up, expert_act, 8*512);

    // Per-expert down projection (different input per expert)
    for e in 0..8 {
        q5_k(down_exps[indices[e]], expert_act[e*512..], expert_down[e*2048..], 2048, 512);
    }

    // Download + weighted accumulate on CPU
    download(expert_down) → accum += weights[e] * expert_out[e]
}
```

---

## Chat Template

```
<|im_start|>system\n{system_message}<|im_end|>\n
<|im_start|>user\n{user_message}<|im_end|>\n
<|im_start|>assistant\n<think>\n\n</think>\n
```

The `<think>\n\n</think>\n` block suppresses Qwen3.5's chain-of-thought reasoning when `enable_thinking=false`.
