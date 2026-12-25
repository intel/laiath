# Dequant-Dot Fusion: W4A16 INT4 GEMV Core Optimization

## Problem: Register Pressure from Separate Dequant + Dot

A naive approach dequantizes INT4 weights to FP16/FP32 first, then performs dot product:
```cpp
// NAIVE: dequant to full vector, then dot
simd<float, VL> weights = dequant_int4(packed_ptr, scale_ptr);  // 2KB for VL=512
float result = reduce(weights * input);
```

At VL=512, the dequantized weight vector alone consumes 2KB (512 × 4 bytes float32).
With ROWS=4 (up kernel), that's 8KB just for weights — exceeding standard GRF capacity.

## Solution: Fused Dequant-Dot

Process INT4 weights in group_size chunks (GS=128), dequantizing and accumulating
the dot product in-place. The full FP16/FP32 weight vector never exists in registers.

```cpp
template <int GS, int VL>
float dequant_dot(const uint8_t* w_ptr, const fp16* scale_ptr,
                  simd<float, VL> input_vec) {
    float acc = 0.0f;
    for (int k = 0; k < VL; k += GS) {
        // Load GS/2 packed bytes = GS INT4 values
        simd<uint8_t, GS/2> packed = block_load<uint8_t, GS/2>(w_ptr + k/2);

        // Extract interleaved lo/hi nibbles
        simd<float, GS/2> lo = convert<float>(packed & 0x0F) - 8.0f;
        simd<float, GS/2> hi = convert<float>(packed >> 4) - 8.0f;

        // Apply per-group scale
        float scale = float(scale_ptr[k / GS]);

        // Interleave back to GS elements and accumulate
        simd<float, GS> weight;
        weight.template select<GS/2, 2>(0) = lo * scale;  // even positions
        weight.template select<GS/2, 2>(1) = hi * scale;  // odd positions

        acc += reduce<float>(weight * input_vec.template select<GS, 1>(k));
    }
    return acc;
}
```

## Register Budget

| Component | Naive | Fused |
|-----------|-------|-------|
| Full weight vector | 2KB (VL=512 float) | 0 |
| Per-chunk weight | 0 | 512B (GS=128 float) |
| Packed uint8 | 64B | 64B |
| Accumulator | 4B | 4B |
| **Total per call** | **~2.1KB** | **~580B** |

With ROWS batching (sharing one input load across ROWS dequant_dot calls),
the savings multiply: ROWS=4 saves 4 × 1.5KB = 6KB of register pressure.

## GPTQ INT4 Nibble Interleaving

GPTQ packs two INT4 values per byte with interleaved layout:
- Byte `b`: low nibble = weight at even index, high nibble = weight at odd index
- `w[2i] = (b & 0x0F) - 8`, `w[2i+1] = (b >> 4) - 8`

The SIMD select with stride-2 (`select<GS/2, 2>(0)` and `select<GS/2, 2>(1)`)
efficiently places lo/hi values at their correct interleaved positions.

## When to Use

- **Always** for decode GEMV: M=1..8, memory-bound, register pressure is the constraint
- **Not needed** for prefill GGEMV: DPAS takes pre-dequantized tiles, different access pattern
- **Not needed** for oneDNN path: oneDNN handles INT4 dequant internally
