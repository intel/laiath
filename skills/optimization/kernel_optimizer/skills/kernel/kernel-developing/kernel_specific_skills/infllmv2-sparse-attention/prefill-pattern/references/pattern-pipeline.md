# InfLLMv2 Prefill Pattern Detection Pipeline

## Model Config (MiniCPM4-8B)

| Parameter | Value |
|-----------|-------|
| nh (num Q heads) | 32 |
| nkvh (num KV heads) | 2 |
| hd (head dim) | 128 |
| topk | 64 |
| sparse_block | 64 |
| kernel_size | 32 |
| kernel_stride | 16 |

GQA ratio: nh / nkvh = 16 Q heads per KV head.

---

## Full Pipeline Diagram

```
Input: Q [bsz, q_len, nh, hd]   KV cache (paged, per block_table)
                |                              |
                v                              v
        +--------------+            +---------------------+
        |   Q (fp16)   |            | Stage 1: K Pooling  |
        +--------------+            | (paged, incremental) |
                |                   +---------------------+
                |                              |
                |                    pooled_k [bsz, nkvh, num_pooled_blocks, hd]
                |                              |
                v                              v
        +----------------------------------------------+
        |         Stage 2: QK GEMM (DPAS)              |
        |  block_scores [bsz, nkvh, q_len, num_pooled] |
        +----------------------------------------------+
                              |
                              v
        +----------------------------------------------+
        |         Stage 3: Max Pooling + Masking        |
        |  pooled_scores [bsz, nkvh, q_len, num_pooled]|
        |  + init/local mask (+inf for forced blocks)   |
        +----------------------------------------------+
                              |
                              v
        +----------------------------------------------+
        |         Stage 4: TopK Selection               |
        |  topk_indices [bsz, nkvh, q_len, 64] int32   |
        +----------------------------------------------+
                              |
                              v
                   Sparse attention mask
                   (used by SDP kernel)
```

---

## Worked Example: 84K Context

**Setup**: kv_len = 84000, q_len = 8192, bsz = 1

### Stage 1: K Pooling

K pooling applies a 1D average pool over the K vectors in the KV cache, operating at the sparse block granularity and striding by kernel_stride.

```
num_kv_blocks = ceil(84000 / 64) = 1313

Pooling window: kernel_size = 32 tokens (in units of the original sequence)
Pooling stride: kernel_stride = 16 tokens

num_pooled_blocks = ceil(kv_len / kernel_stride)
                  = ceil(84000 / 16) = 5250

pooled_k shape: [1, 2, 5250, 128]   (fp16)
```

**Paged K pooling**: The kernel reads K vectors through `block_table[bsz, max_num_blocks]`. For each pooled output position `p`:
- Compute the center token index: `center = p * kernel_stride`
- Gather K vectors from `[center - kernel_size/2, center + kernel_size/2)` using block_table lookups
- Average the gathered K vectors to produce `pooled_k[:, :, p, :]`

**Incremental pooling**: On subsequent decode steps, only new pooled positions need computing. The `start_pooled_block` parameter skips already-computed positions:
```
start_pooled_block = (prev_kv_len) // kernel_stride
# Only compute pooled_k[:, :, start_pooled_block:, :]
```

### Stage 2: QK GEMM

Compute dot-product scores between every Q position and every pooled K position.

```
block_scores = Q @ pooled_k^T

Q reshaped:           [1, 2, 16, 8192, 128]   (grouped by KV head, 16 Q heads each)
pooled_k:             [1, 2, 5250, 128]
block_scores (raw):   [1, 2, 16, 8192, 5250]   (per Q head)
block_scores (maxed): [1, 2, 8192, 5250]        (max over 16 Q heads in GQA group)
```

**FLOPS estimate**:
```
Per KV head: 16 * 8192 * 5250 * 128 * 2 = 176.2 GFLOPS
Total (2 KV heads): 352.3 GFLOPS
```

The max-over-GQA-group reduction selects the maximum score across the 16 Q heads sharing each KV head, producing a single importance score per (q_pos, pooled_kv_pos) pair.

### Stage 3: Max Pooling + Init/Local Masking

Pool the fine-grained block_scores down to sparse_block-aligned granularity, then apply init/local masks.

```
POOLING_STRIDE = sparse_block / kernel_stride = 64 / 16 = 4

num_pooled = ceil(num_pooled_blocks / POOLING_STRIDE)
           = ceil(5250 / 4) = 1313

pooled_scores shape: [1, 2, 8192, 1313]
```

Each pooled score is the **max** over POOLING_STRIDE=4 consecutive fine-grained scores, aligning the output to sparse_block boundaries (each output position corresponds to one 64-token KV block).

**Init/Local mask logic**:

For each (q_pos, kv_block_idx) pair, force certain blocks to be selected by setting their score to +inf (65504 in fp16):

```python
# q_pool_idx: which pooled KV block contains the current Q position
q_pool_idx = q_pos // sparse_block   # e.g., q_pos=8000 -> q_pool_idx=125

for kv_idx in range(num_pooled):     # kv_idx is the KV block index
    is_init  = (kv_idx < init_block)  # init_block = 2
    is_local = (kv_idx <= q_pool_idx) and (kv_idx + local_block >= q_pool_idx)
                                       # local_block = 4

    if is_init or is_local:
        pooled_scores[:, :, q_pos, kv_idx] = 65504.0  # +inf in fp16
```

- **init blocks** (first 2 blocks = tokens 0..127): Always attended. Captures BOS/system prompt.
- **local blocks** (4 blocks around current Q): Always attended. Captures recent context.
  - For q_pool_idx=125: local range is kv_idx in [122, 125] (4 blocks ending at current).

After masking, the forced blocks are guaranteed to survive topk selection.

### Stage 4: TopK Selection

Select the top-64 KV blocks per Q position per KV head.

```
Input:  pooled_scores [1, 2, 8192, 1313]
Output: topk_indices  [1, 2, 8192, 64]    int32

topk_indices[b, h, q, :] = argsort(pooled_scores[b, h, q, :], descending=True)[:64]
```

Each index in topk_indices is a KV block index (0..1312), identifying which 64-token block of the KV cache to attend to. The sparse SDP kernel uses these indices to gather the relevant KV blocks through the block_table.

**Sparsity ratio**: 64 / 1313 = 4.9% of KV blocks selected (95.1% pruned).

---

## Summary of Tensor Shapes (84K example)

| Stage | Tensor | Shape | Dtype |
|-------|--------|-------|-------|
| Input | Q | [1, 8192, 32, 128] | fp16 |
| 1 | pooled_k | [1, 2, 5250, 128] | fp16 |
| 2 | block_scores | [1, 2, 8192, 5250] | fp32 |
| 3 | pooled_scores | [1, 2, 8192, 1313] | fp32 |
| 3 | masked_scores | [1, 2, 8192, 1313] | fp32 |
| 4 | topk_indices | [1, 2, 8192, 64] | int32 |
