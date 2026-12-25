---
name: infllmv2-vllm-integration
description: >
  InfLLMv2 sparse attention integration into vLLM V1 on Intel XPU.
  Covers the INFLLMV2_ESIMD_ATTN attention backend, metadata builder,
  KV cache update, dense/sparse dispatch, incremental K pooling cache,
  pre-allocated decode buffers, and environment variable toggles.
  Use this skill when adding, modifying, or debugging the vLLM attention
  backend for InfLLMv2, or understanding how sparse attention plugs into
  vLLM's V1 architecture.
  Trigger for: "INFLLMV2_ESIMD_ATTN", "vLLM sparse backend", "attention backend",
  "infllmv2_esimd_attn.py", "vLLM integration sparse". Depends on
  infllmv2-prefill-pattern, infllmv2-decode-pattern, infllmv2-kernel-build.
---

# InfLLMv2 vLLM V1 Integration (Intel XPU)

The InfLLMv2 backend is a vLLM V1 attention backend that transparently switches
between dense and sparse paged SDP based on sequence length.

## Architecture

```
vLLM V1 Scheduler
  → AttentionLayer.forward(query, key, value, kv_cache, attn_metadata, output)
    → InfLLMv2EsimdAttentionImpl.forward()
      → do_kv_cache_update() — triton_reshape_and_cache_flash
      → if max_seq_len <= 8192:  _forward_dense()
      → elif is_decode:          _forward_sparse_decode()
      → else (long prefill):     _forward_sparse_prefill()
```

## Key Classes

### InfLLMv2EsimdAttentionBackend

```python
class InfLLMv2EsimdAttentionBackend(AttentionBackend):
    accept_output_buffer = True
    forward_includes_kv_cache_update = False  # CRITICAL: separate KV update
    supported_dtypes = [torch.bfloat16, torch.float16]

    @classmethod
    def get_supported_head_sizes(cls): return [128]

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, ...):
        return (2, num_blocks, block_size, num_kv_heads, head_size)
```

**CRITICAL**: `forward_includes_kv_cache_update = False` means the base class calls
`do_kv_cache_update()` separately. If set to `True` (default), KV cache is never populated.

### InfLLMv2EsimdAttentionMetadata

```python
@dataclass
class InfLLMv2EsimdAttentionMetadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor   # [batch+1] cumulative q positions
    max_seq_len: int
    seq_lens: torch.Tensor          # [batch] per-sequence KV lengths
    block_table: torch.Tensor       # [batch, max_blocks] page mapping
    slot_mapping: torch.Tensor      # [num_tokens] for KV cache update
    causal: bool = True
```

### InfLLMv2EsimdAttentionImpl

Key state managed across forward calls:

```python
# Incremental K pooling cache (avoids full recompute each decode step)
self._cached_pooled_k: dict[int, torch.Tensor]  # batch_idx → pooled_k
self._cached_seq_len: dict[int, int]             # batch_idx → seq_len

# Pre-allocated decode buffers (grow-only, reused across steps)
self._buf_block_scores: torch.Tensor     # [batch, nh, 1, num_pooled_blocks]
self._buf_kv_block_scores: torch.Tensor  # [batch, nkvh, 1, num_pooled_blocks]
self._buf_pooled_scores: torch.Tensor    # [batch, nkvh, 1, num_pooled]
self._buf_topk_output: torch.Tensor      # [batch, nkvh, 1, TOPK]
```

## Dispatch Logic

```python
def forward(self, ...):
    max_seq_len = attn_metadata.max_seq_len
    is_decode = (attn_metadata.max_query_len == 1)

    if max_seq_len <= self.dense_len:    # <= 8192
        self._forward_dense(...)          # Standard paged SDP
    elif is_decode:
        self._forward_sparse_decode(...)  # Pattern detect → sparse SDP
    else:
        self._cached_pooled_k.clear()     # Prefill invalidates decode cache
        self._forward_sparse_prefill(...) # Pattern detect → mask convert → sparse SDP
```

## KV Cache Update

Handled separately from forward (because `forward_includes_kv_cache_update = False`):

```python
def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
    key_cache, value_cache = kv_cache.unbind(0)
    triton_reshape_and_cache_flash(key, value, key_cache, value_cache,
                                    slot_mapping, self.kv_cache_dtype,
                                    layer._k_scale, layer._v_scale)
```

## Sparse Decode Flow (Detailed)

```python
def _forward_sparse_decode(self, query, kv_cache, output, attn_metadata):
    # 1. Incremental K pooling
    if batch==1 and max_sl == cached_sl + 1:
        # Reuse cached pooled_k, update last 2 blocks
        start_block = max(0, num_pooled_blocks - 2)
    else:
        # Full recompute
        start_block = 0
    esimd_k_pooling_paged(kv_cache, k_pooled, block_table, seq_lens,
                          ..., start_block)

    # 2. Pattern detection
    q_fp16 = query.view(batch, nh, hd).unsqueeze(2).half()
    esimd_pattern_decode(q_fp16, k_pooled, block_scores, kv_block_scores,
                         pooled_scores, topk_output, ...)

    # 3. Force last block (GPU-side, no CPU sync)
    sparse_mask = topk_output.squeeze(2).int()
    esimd_force_last_block(sparse_mask, seq_lens, nkvh, sparse_block)

    # 4. Sparse SDP
    esimd_sdp_paged_sparse(query, kv_cache, output, block_table, seq_lens,
                           query_start_loc, sparse_mask, dummy_cnt,
                           nh, nkvh, hd, block_size, max_sl, scale,
                           is_decode=1, topk)
```

## Sparse Prefill Flow (Detailed)

```python
def _forward_sparse_prefill(self, query, kv_cache, output, attn_metadata):
    # 1. Full K pooling from paged cache
    esimd_k_pooling_paged(kv_cache, k_pooled, ..., start_block=0)

    # 2. Cache for subsequent decode
    self._cached_pooled_k[0] = k_pooled
    self._cached_seq_len[0] = max_sl

    # 3. Pattern detection (prefill)
    q_fp16 = query.view(q_len, nh, hd).permute(1,0,2).unsqueeze(0).half()
    esimd_pattern_prefill(q_fp16, k_pooled, block_scores, pooled_scores,
                          topk_per_token, ...)

    # 4. Mask convert (per-token → per-q-block union)
    mask_orig = topk_per_token.squeeze(0).int()  # [nkvh, q_len, 64]
    esimd_mask_convert(mask_orig, mask_out, mask_cnt_out,
                       q_len, nkvh, total_kv_blocks)

    # 5. Sparse prefill SDP
    esimd_sdp_paged_sparse(query, kv_cache, output, block_table, seq_lens,
                           qsl, sparse_mask, sparse_mask_cnt,
                           nh, nkvh, hd, block_size, max_sl, scale,
                           is_decode=0, topk)
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `INFLLMV2_SPARSE_PREFILL` | `1` | `0` = run pattern detection but use dense SDP |
| `INFLLMV2_SPARSE_DECODE` | `1` | `0` = skip pattern detection, use dense SDP |
| `INFLLMV2_DEBUG_TRACE` | `0` | `1` = log tensor stats (NaN/inf/min/max/mean) |

## Usage

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="path/to/MiniCPM4-8B",
    dtype="bfloat16",
    block_size=128,         # Must be >= 64 (sparse block size)
    max_model_len=131072,   # Long context
    attention_backend="INFLLMV2_ESIMD_ATTN",
)
```

## Pitfalls

1. **`block_size` must be >= 64**: The sparse SDP reads 64 tokens per sparse block.
   With `block_size=128`, one sparse block fits within one page.

2. **Prefill clears decode cache**: `_forward_sparse_prefill` calls
   `_cached_pooled_k.clear()` because prefill recomputes the full K pooling.

3. **Query dtype conversion**: Pattern detection kernels require FP16 input.
   If model runs in BF16, the query is converted: `q_for_pattern.half()`.

4. **Pre-allocated buffers are zeroed each step**: `_ensure_decode_bufs` zeros only
   the active portion `[:batch, :, :, :num_pooled_blocks]`, not the full tensor.

## Assets

| File | Purpose |
|------|---------|
| `assets/infllmv2_esimd_attn.py` | Complete vLLM backend implementation |
| `assets/test_minicpm4_8b_infllmv2_xpu.py` | E2E test with sparse/dense modes |

## References

| File | Purpose |
|------|---------|
| `references/vllm-v1-attention-api.md` | vLLM V1 attention backend interface |
| `references/incremental-pooling.md` | Incremental K pooling cache design |

## Related Skills

| Skill | When to use |
|-------|-------------|
| `infllmv2-sparse-attention` | Full pipeline overview |
| `infllmv2-kernel-build` | Building the kernel package |
| `vllm-xpu-bmg-setup` | vLLM XPU setup and testing |
| `kernel_xpu_integration_linux` | PyTorch extension build pipeline |
