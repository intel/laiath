# Paged KV Cache Addressing in Sparse SDP Kernels

## vLLM Paged KV Cache Layout

vLLM allocates KV cache as a single contiguous tensor with the following shape:

```
kv_cache[2, num_phys_blocks, block_size, nkvh, hd]
```

- Dimension 0: K (index 0) vs V (index 1)
- `num_phys_blocks`: total physical pages in the pool
- `block_size`: tokens per page (typically 128 for ESIMD kernels)
- `nkvh`: number of KV heads (2 for MiniCPM4-8B)
- `hd`: head dimension (128 for MiniCPM4-8B)

A per-sequence **block table** maps logical token positions to physical pages:

```
block_table[batch, max_logical_blocks]
```

`block_table[b][i]` gives the physical page index storing tokens `[i*block_size, (i+1)*block_size)` for batch element `b`.

## Sparse Block to Physical Address Translation

Given a sparse attention block index `kv_blk_id` (from topk selection or init/local mask), the kernel must translate it to a physical memory address in the paged cache:

```
logical_tok  = kv_blk_id * 64          // sparse_block = 64 tokens
pg_idx       = logical_tok / block_size // which logical page
pg_off       = logical_tok % block_size // token offset within page
phys_pg      = block_table[batch_idx][pg_idx]
Y_base       = phys_pg << phys_block_shift + pg_off
```

### phys_block_shift Calculation

The shift converts a physical page index to a token-row offset in the 2D surface:

```
phys_block_shift = log2(block_size)         // simple case
phys_block_shift = ctz(stride(1) / stride(2))  // general case
```

The general case using `ctz` (count trailing zeros) of the stride ratio handles non-contiguous layouts. This is critical because vLLM's physical layout is `[num_blocks, 2, block_size, nkvh, hd]` but the kernel sees it as a logical `[2, num_blocks, block_size, nkvh, hd]` view via `permute`. The strides may not match a simple `block_size` shift.

**Historical bug**: Using `log2(block_size)` instead of the stride-based calculation caused multi-token prefill to produce garbage while single-token decode appeared correct (because single-token only touches one block with offset 0).

## 2D Surface Setup for ESIMD Loads

ESIMD 2D block loads (`lsc_load_2d`) treat the KV cache as a 2D surface:

```
surf_w   = nkvh * hd * sizeof(fp16) - 1    // surface width in bytes, minus 1
surf_h   = 0x3FFFFF                          // max surface height (don't care, clamped by Y)
surf_p   = nkvh * hd * sizeof(fp16)          // surface pitch = width (contiguous rows)
```

- **X coordinate**: selects which KV head and which head-dimension slice
- **Y coordinate**: `Y_base + token_offset_within_sparse_block` selects the token row

### K Cache Load (VNNI Transposed)

K is loaded as `uint32_t` with VNNI transposition at load time:

```cpp
lsc_load_2d<uint32_t, K_TILE_W/2, K_TILE_H, ...>(k_surf, x_off, y_off)
```

VNNI format packs 2 fp16 values into 1 uint32_t along the K dimension, which is the layout DPAS expects for the B operand. This eliminates a separate transpose step.

### V Cache Load (Direct fp16)

V is loaded as fp16 directly:

```cpp
lsc_load_2d<fp16, V_TILE_W, V_TILE_H, ...>(v_surf, x_off, y_off)
```

V is then scattered into SLM in DPAS-friendly layout (transposed relative to the load order) for the VS multiplication.

### V Cache Base Address

The V cache starts at an offset from the K cache base:

```
v_base = kv_cache_ptr + kv_stride_split
```

where `kv_stride_split` is the stride of dimension 0 (the K/V split dimension) in bytes. This equals `num_phys_blocks * block_size * nkvh * hd * sizeof(fp16)`.

## Constraint: block_size >= sparse_block

The sparse attention block size is fixed at 64 tokens. The vLLM page size (`block_size`) must be >= 64 so that one sparse block fits within at most one page boundary.

- **block_size = 128**: One sparse block (64 tokens) fits entirely within one physical page. Simple addressing: `pg_idx = logical_tok / 128`, `pg_off = logical_tok % 128`. Two sparse blocks per page.
- **block_size = 64**: One sparse block maps exactly to one page. Also works.
- **block_size < 64**: A single sparse block would span multiple pages with potentially non-contiguous physical addresses. **Not supported.**

For E2E vLLM runs, use `block_size=128`.

## Scattered Access Pattern and Bandwidth Impact

### Dense vs Sparse Access

In **dense** prefill/decode, KV blocks are accessed sequentially (block 0, 1, 2, ..., N). This results in:
- Sequential Y coordinates in the 2D surface
- Effective L3 cache prefetching
- Peak bandwidth: **~277 GB/s** (decode) on BMG

In **sparse** prefill, the topk-selected blocks are scattered across the sequence:
- Y_base values are essentially random (e.g., blocks 3, 17, 42, 58, ...)
- L3 hardware prefetch is defeated (no sequential pattern to predict)
- Effective bandwidth: **~94 GB/s** on BMG

### The Crossover Tradeoff

Despite the ~3x lower bandwidth efficiency, sparse attention wins at long sequences because it reads a **constant** amount of data:

| Approach | Data Read                        | At kv_len=8192 |
|----------|----------------------------------|-----------------|
| Sparse   | topk_blocks x block_KB = **4 MB** (constant) | 4 MB            |
| Dense    | kv_len x 1 KB per token (growing)             | 8 MB            |

Sparse reads 4 MB at ~94 GB/s = ~43 us.
Dense reads kv_len * 1 KB at ~277 GB/s.

**Crossover point**: Sparse wins when `kv_len * 1KB / 277 > 4MB / 94`, i.e., `kv_len > ~4096 tokens`.

Below 4096 tokens, dense is faster due to higher bandwidth efficiency. This is why InfLLMv2 uses a `dense_len` threshold (default 8192) below which it falls back to dense attention.
