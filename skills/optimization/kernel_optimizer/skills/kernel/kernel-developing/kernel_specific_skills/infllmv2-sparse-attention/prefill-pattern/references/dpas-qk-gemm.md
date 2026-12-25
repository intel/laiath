# DPAS QK GEMM for InfLLMv2 Pattern Detection

## DPAS Instruction Overview

The Xe2 (BMG) DPAS (Dot Product Accumulate Systolic) instruction computes an 8x8 matrix tile:

```
xmx::dpas<8, 8, float, float, half, half>(acc, src1, src2)
//         M  N  acc_t  dst_t  src1_t src2_t

// Computes: acc[8x8] += src1[8xK] * src2[KxN]
// For FP16: K = 8 (systolic depth) per invocation
//           Need HD/8 invocations to cover full head_dim=128
```

Each DPAS invocation processes K=8 FP16 elements along the reduction dimension. For head_dim=128, we need 128/8 = 16 DPAS invocations to compute one full dot product tile.

---

## Template Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| NUM_HEADS (nh) | 32 | Number of Q attention heads |
| NUM_KV_HEADS (nkvh) | 2 | Number of KV attention heads |
| GQA_SIZE | 16 | nh / nkvh, Q heads per KV head |
| HEAD_DIM (hd) | 128 | Head dimension |
| VS | 32 | Q positions processed per thread (vertical strip) |
| KERNEL_STRIDE | 16 | Pooling stride for K |
| DPAS_K | 8 | Systolic depth for FP16 |
| HD_CHUNKS | 16 | HEAD_DIM / DPAS_K = 128 / 8 |

---

## Q Tile Loading (Usage 1 — Row-Major)

Q is loaded as a 2D surface in row-major layout (DPAS Usage 1):

```
Surface: Q [bsz, q_len, nh, hd]  (fp16)

Each 2D load fetches an 8x16 tile:
  - 8 rows = 8 consecutive Q positions
  - 16 cols = 16 fp16 values (= 8 DPAS K-elements * 2 bytes)

2D surface descriptor:
  surface_width  = hd * sizeof(fp16) = 256 bytes
  surface_height = q_len
  surface_pitch  = nh * hd * sizeof(fp16)
  start_x        = k_chunk * 16 * sizeof(fp16)   // byte offset along hd
  start_y        = q_start                         // Q position offset

Load: lsc_load_2d<half, 8, 16, 1, false, false>(...)
      // 8 rows, 16 cols, 1 block, no transpose, no VNNI transform
```

Each thread loads VS=32 Q positions in 4 tiles of 8 rows each.

---

## K Tile Loading (Usage 2 — VNNI Transposed)

Pooled K is loaded in VNNI-transposed format (DPAS Usage 2):

```
Surface: pooled_k [bsz, nkvh, num_pooled_blocks, hd]  (fp16)

Each 2D load fetches an 8x16 tile as uint32_t (VNNI packed):
  - Physical: 8 rows x 16 uint32_t columns
  - Logical: 16 K positions x 8 fp16 values (transposed + VNNI packed)
  - VNNI packing: 2 fp16 values packed into 1 uint32_t

2D surface descriptor:
  surface_width  = hd * sizeof(fp16) = 256 bytes
  surface_height = num_pooled_blocks
  surface_pitch  = hd * sizeof(fp16) = 256 bytes
  start_x        = k_chunk * 8 * sizeof(uint32_t)  // byte offset along hd
  start_y        = kv_start                          // pooled K block offset

Load: lsc_load_2d<uint32_t, 8, 16, 1, true, true>(...)
      //           type     rows cols blocks transpose vnni_transform
```

The `transpose=true, vnni_transform=true` flags instruct the 2D load unit to perform the layout transformation in hardware, avoiding explicit data shuffling.

---

## DPAS Invocation with GQA Loop

The QK GEMM computes scores for all GQA_SIZE=16 Q heads sharing one KV head, then takes the max across heads:

```cpp
// Per thread: VS=32 Q positions, processes KV in chunks of 8 pooled blocks
// acc[GQA_SIZE][VS_TILES] where VS_TILES = VS/8 = 4

// Initialize accumulators
simd<float, 8 * 8> acc[GQA_SIZE][VS_TILES];  // 16 heads x 4 tiles x 64 floats
for (int g = 0; g < GQA_SIZE; g++)
    for (int t = 0; t < VS_TILES; t++)
        acc[g][t] = 0.0f;

// Load K tile (shared across all GQA heads)
// 8 pooled K positions, VNNI transposed
simd<uint32_t, 8 * 16> K_tile;   // [8x16] uint32_t = [16x8] fp16 logically

for (int kc = 0; kc < HD_CHUNKS; kc++) {
    // Load K chunk: 8 pooled positions x 8 fp16 values (one DPAS K-step)
    K_tile = lsc_load_2d<uint32_t, 8, 16, 1, true, true>(
        k_surface, kc * 8 * sizeof(uint32_t), kv_block_offset);

    // For each Q head in the GQA group
    for (int g = 0; g < GQA_SIZE; g++) {
        // For each vertical strip of 8 Q positions
        for (int t = 0; t < VS_TILES; t++) {
            // Load Q chunk: 8 Q positions x 16 fp16 values
            simd<half, 8 * 16> Q_tile = lsc_load_2d<half, 8, 16, 1, false, false>(
                q_surface_for_head[g], kc * 16 * sizeof(half), q_start + t * 8);

            // DPAS: acc[8x8] += Q[8xK] * K[Kx8]
            acc[g][t] = xmx::dpas<8, 8, float, float, half, half>(
                acc[g][t],    // accumulator [8x8] flattened to [64]
                Q_tile,       // Usage 1: [8x16] fp16 row-major
                K_tile        // Usage 2: [8x16] uint32_t VNNI transposed
            );
        }
    }
}

// Max-reduce across GQA heads
simd<float, 8> max_scores[VS_TILES];
for (int t = 0; t < VS_TILES; t++) {
    max_scores[t] = extract_diagonal_or_col(acc[0][t]);  // first head
    for (int g = 1; g < GQA_SIZE; g++) {
        max_scores[t] = max(max_scores[t], extract_diagonal_or_col(acc[g][t]));
    }
}
```

**Note**: The actual implementation processes 8 pooled K positions per iteration (one DPAS N-dimension). The outer loop iterates over kv chunks, and the inner HD_CHUNKS loop accumulates the full dot product for those 8 K positions.

---

## Online Softmax Integration

The QK scores feed into online softmax for numerical stability during the subsequent pooling and topk stages:

```cpp
// For each KV chunk of 8 pooled positions:
// 1. Compute QK scores via DPAS (as above)
// 2. Update running statistics

// Per Q position, maintain:
float row_max;      // running maximum score
float row_sum_exp;  // running sum of exp(score - row_max)

// After computing scores[8] for 8 new K positions:
float new_max = max(row_max, max(scores));
float scale = exp(row_max - new_max);        // rescale factor

row_sum_exp = row_sum_exp * scale;           // rescale old sum
row_sum_exp += sum(exp(scores - new_max));   // add new contributions
row_max = new_max;                           // update max
```

In practice, the pattern detection QK GEMM does NOT need full softmax — it only needs raw scores for max-pooling and topk. The online softmax is used in the sparse SDP kernel, not the pattern detection stage.

---

## Performance Characteristics

**Compute intensity**:
```
Per DPAS invocation: 8 * 8 * 8 * 2 = 1024 FLOPs (M=8, N=8, K=8, mul+add)
Data loaded: Q tile = 8*16*2 = 256 bytes, K tile = 8*16*4 = 512 bytes

Arithmetic intensity per invocation: 1024 / 768 = 1.33 FLOP/byte
```

**Bottleneck analysis**:
- The QK GEMM in pattern detection is **compute-bound** at large q_len and num_pooled
- However, DPAS utilization is limited by 2D surface load latency:
  - Each 2D load has ~100 cycle latency on Xe2
  - GQA loop (16 heads) helps amortize K loads (loaded once, reused 16 times)
  - Q loads are unique per head, limiting reuse
- Prefetching and double-buffering are critical to hide load latency
- The K tile is the most reused operand (shared across GQA_SIZE=16 heads and VS_TILES=4 strips)

**Scaling with context length**:
- At 84K: 5250 pooled blocks, ~352 GFLOPS total QK GEMM
- At 128K: 8000 pooled blocks, ~537 GFLOPS total QK GEMM
- Linear in both q_len and num_pooled_blocks
