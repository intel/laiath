# Incremental K Pooling Cache Design

## Problem Statement

Full K pooling at every decode step reads the entire KV cache to compute pooled representations:

```
Full pooling traffic per layer per KV head:
  128K tokens * 128 HD * 2 bytes = 32 MB

Incremental pooling traffic:
  2 blocks * 64 tokens * 128 HD * 2 bytes = 16 KB
```

**Savings: 2000x** at 128K sequence length. This is critical because K pooling is currently the bottleneck in sparse decode (0.8ms Python loop vs 0.04ms SDP kernel).

## Cached State

```python
# Per-request cached state
_cached_pooled_k: dict[int, torch.Tensor]   # request_id -> [num_kv_heads, num_pooled_blocks, HD]
_cached_seq_len: dict[int, int]              # request_id -> seq_len at last full compute
```

## Update Logic

```python
def update_pooled_k(request_id, k_cache, seq_len, block_table):
    cached_sl = _cached_seq_len.get(request_id, 0)

    if batch_size == 1 and seq_len == cached_sl + 1:
        # INCREMENTAL path: only recompute affected blocks
        start_block = max(0, seq_len // STRIDE - 2)  # N-2 blocks
        num_pooled = (seq_len + STRIDE - 1) // STRIDE

        # Extend cached tensor if new pooled block appeared
        if num_pooled > _cached_pooled_k[request_id].shape[1]:
            _cached_pooled_k[request_id] = extend_tensor(...)

        # Run pooling kernel with start_pooled_block=start_block
        k_pooling_kernel(k_cache, _cached_pooled_k[request_id],
                         block_table, start_pooled_block=start_block)
    else:
        # FULL RECOMPUTE path
        start_block = 0
        _cached_pooled_k[request_id] = allocate_fresh(num_pooled)
        k_pooling_kernel(k_cache, _cached_pooled_k[request_id],
                         block_table, start_pooled_block=0)

    _cached_seq_len[request_id] = seq_len
    return _cached_pooled_k[request_id]
```

## Why 2 Blocks (N-2 Start)

The pooling kernel uses:
- `KERNEL_SIZE = 32` (tokens per pooling window)
- `STRIDE = 16` (tokens between consecutive pooled blocks)

A new token at position T affects:
```
pooled_block[T // STRIDE]         -- the block containing T
pooled_block[T // STRIDE - 1]     -- the previous block (overlapping window)
```

Using `start_block = max(0, N-2)` where N = current number of pooled blocks ensures both affected blocks are recomputed. This is conservative but safe.

Example: seq_len goes from 8191 to 8192 (token at position 8191):
```
pooled_block = 8191 // 16 = 511
Must recompute: blocks 510 and 511
start_block = max(0, 512 - 2) = 510  (correct)
```

## Cache Invalidation

- **Prefill**: Always clears cache for that request. Prefill adds many tokens at once, making incremental update impractical. Full recompute cost is amortized over prefill's larger workload.
- **Request completion**: Remove entry from both dicts.
- **Preemption/swap**: Clear cache (block table may change).

## Kernel Support

The pooling kernel accepts a `start_pooled_block` parameter:

```cpp
// In k_pooling kernel
if (pooled_block_idx < start_pooled_block) {
    return;  // Early exit, cached value is still valid
}
// Otherwise compute pooling for this block
```

This means the kernel launch covers all blocks but threads for cached blocks exit immediately. Alternative: adjust launch grid to only cover `[start_block, num_pooled)`.

## Limitations

1. **Batch > 1**: Falls back to full recompute. Different sequences advance at different rates; tracking per-sequence incremental state with batched kernel launch is complex.

2. **Non-sequential**: If seq_len != cached_sl + 1 (e.g., speculative decoding with multiple tokens), falls back to full recompute with appropriate start_block.

3. **Memory overhead**: Cached pooled K at 84K tokens:
   ```
   8 KV heads * (84K/16 pooled blocks) * 128 HD * 2 bytes = 2.7 MB per layer
   28 layers total = 75.6 MB
   ```
   Modest compared to full KV cache.

4. **Correctness dependency**: Relies on paged KV cache blocks not being reassigned/moved between steps for the same request. This is guaranteed by vLLM's block manager for active requests.

## Expected Impact

At 128K sequence length with batch=1:
- Current full pooling: ~0.8ms (Python loop + kernel)
- Incremental pooling: ~0.01ms (2-block kernel + minimal Python)
- **Total sparse decode**: 0.84ms -> 0.05ms, bringing sparse closer to dense performance at long contexts
