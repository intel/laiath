# GGUF Quantized GEMV Optimization Stages and Per-Format Kernels

Extracted from `SKILL.md` for `gemv-gguf-quant`.

## Optimization Stages

### Stage 1: Pre-compute scales and mins (Host)

GGML Q4_K/Q5_K/Q6_K store scales as 6-bit integers inside super-blocks with a shared
`d` multiplier. Pre-compute on CPU to avoid GPU ALU overhead:

```cpp
// Host preprocessing (per row, per sub-block)
fp16 scale_precomputed = (fp16)(d * sc_6bit_value);
fp16 min_precomputed   = (fp16)(dmin * mn_6bit_value);
```

This is NOT cheating — the total memory is the same or less (fp16 scale/min replaces
the packed 6-bit + d/dmin fields). Zero extra memory.

### Stage 2: Pre-shuffle bit buffers (Host, Q5_K/Q6_K only)

The critical optimization. Rearranges bits within qh so that GPU bit extraction
produces **contiguous** elements instead of **strided** elements.

**Why**: Extracting bit `b` from all qh bytes gives elements at stride-8 (Q5_K) or
stride-4 (Q6_K). The stride-8 scatter-add on 32 GRF costs **15.1 us** — 100% of the
performance gap vs roofline.

**Solution**: Bit-transpose qh on CPU (same bytes, zero memory increase) so that
each bit-plane maps to a contiguous block of elements.

#### Q5_K Pre-shuffle (1-bit fields, stride-8 → stride-1)

Original: `qh[j] bit b → element 8j+b` (stride-8 for fixed b)
Shuffled: `qh[j] bit b → element 64b+j` (stride-1 for fixed b)

For each 64-byte chunk (512 elements), process 8 groups of 8 bytes:

```cpp
// shuffled[8g+p] bit b = original[8b+g] bit p
void preshuffle_qh5(const uint8_t* orig, uint8_t* shuf, int total_bytes) {
    for (int chunk = 0; chunk < total_bytes; chunk += 64) {
        for (int g = 0; g < 8; g++) {
            for (int p = 0; p < 8; p++) {
                uint8_t result = 0;
                for (int b = 0; b < 8; b++)
                    result |= ((orig[chunk + 8*b + g] >> p) & 1) << b;
                shuf[chunk + 8*g + p] = result;
            }
        }
    }
}
```

GPU kernel change:
```cpp
// BEFORE (stride-8 scatter, 15.1 us overhead):
weight_f.select<64, 8>(bit) += ef * 16.0f;

// AFTER (stride-1 contiguous, ~0 overhead):
weight_f.select<64, 1>(bit * 64) += ef * 16.0f;
```

#### Q6_K Pre-shuffle (2-bit fields, stride-4 → stride-1)

Original: `qh[j] field p → element 4j+p` (stride-4 for fixed p)
Shuffled: `qh[j] field p → element 128p+j` (stride-1 for fixed p)

For each 128-byte chunk (512 elements):

```cpp
// shuffled[j] field p = orig[32*p + j/4] field (j%4)
void preshuffle_qh6(const uint8_t* orig, uint8_t* shuf, int total_bytes) {
    for (int chunk = 0; chunk < total_bytes; chunk += 128) {
        for (int j = 0; j < 128; j++) {
            uint8_t result = 0;
            for (int p = 0; p < 4; p++) {
                uint8_t val = (orig[chunk + 32*p + j/4] >> ((j%4)*2)) & 3;
                result |= val << (2*p);
            }
            shuf[chunk + j] = result;
        }
    }
}
```

GPU kernel change:
```cpp
// BEFORE (stride-4):
weight_f.select<128, 4>(p) += ef * 16.0f;

// AFTER (stride-1):
weight_f.select<128, 1>(p * 128) += ef * 16.0f;
```

### Stage 3: Kernel Inner Loop Pattern

All four kernels follow the same high-performance pattern:

```cpp
constexpr int VL = 512;    // elements per K iteration
constexpr int ROWS = 4;    // threads per workgroup
constexpr int GS = 32;     // sub-block size

simd<float, 8> acc(0.0f);  // 8 partial accumulators
int ai = 0;

#pragma unroll
for (int iter = 0; iter < K_DIM / VL; iter++) {
    const int k = iter * VL;

    // === LOAD (all block_load, maximum bandwidth) ===
    simd<fp16, VL> act = block_load<fp16, VL>(x + k);
    simd<float, VL> act_f = act;
    simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(...);
    // + qh load if Q5_K/Q6_K
    simd<fp16, VL/GS> sc_h = block_load<fp16, VL/GS>(...);
    simd<fp16, VL/GS> mn_h = block_load<fp16, VL/GS>(...);
    simd<float, VL/GS> sc_f = sc_h, mn_f = mn_h;

    // === UNPACK ql nibbles (stride-2 interleave) ===
    simd<float, VL> weight_f;
    for (int c = 0; c < VL/2/64; c++) {
        auto p = ql_data.select<64, 1>(c * 64);
        weight_f.select<64, 2>(c*128)     = p & 0x0F;      // lo nibbles
        weight_f.select<64, 2>(c*128 + 1) = (p >> 4) & 0x0F; // hi nibbles
    }

    // === ADD qh bits (stride-1 after pre-shuffle) ===
    // Q5_K: 8 iterations × 64 values
    for (int bit = 0; bit < 8; bit++) {
        simd<float, 64> ef = (qh_data >> bit) & 1;
        weight_f.select<64, 1>(bit * 64) += ef * 16.0f;
    }
    // Q6_K: 4 iterations × 128 values
    for (int p = 0; p < 4; p++) {
        simd<float, 128> ef = (qh_data >> (2*p)) & 3;
        weight_f.select<128, 1>(p * 128) += ef * 16.0f;
    }

    // === DEQUANT per sub-block ===
    for (int sb = 0; sb < VL/GS; sb++) {
        float s = sc_f[sb], m = mn_f[sb];
        weight_f.select<32, 1>(sb*32) = weight_f.select<32, 1>(sb*32) * s - m;
    }

    // === MONOLITHIC DOT PRODUCT (not per-sub-block!) ===
    float dot = esimd_detail::sum<float, float, VL>(weight_f * act_f);
    acc[ai] += dot;
    ai = (ai + 1) & 7;
}

y[row] = (fp16)esimd_detail::sum<float, float, 8>(acc);
```

### Stage 4: Patterns and Tuning

| Parameter | Value | Why |
|-----------|-------|-----|
| VL | 512 | Maximum block_load efficiency; 8 K-iterations for K=4096 |
| ROWS | 4 | 1024 WGs on BMG (32 XE cores × 32 WGs/core); good occupancy |
| GS | 32 | Matches GGML sub-block size; 16 scale/min values per iteration |
| Accumulators | 8 | Hides FMA latency; round-robin `ai = (ai+1) & 7` |
| Dot style | Monolithic VL-wide | Single `sum<float,float,512>` is faster than 16× `sum<32>` |
| GRF mode | Standard (128) | Higher occupancy > more registers; no spills observed |
| Unroll | `#pragma unroll` | Full unroll of K loop (8 iterations) |

---

## Q4_K Kernel (Simplest)

No qh buffer. Just nibble unpack + dequant + dot.

```cpp
// Load + unpack
simd<uint8_t, 256> ql = block_load<uint8_t, 256>(ql_ptr + row*(K/2) + k/2);
simd<float, 512> w;
for (int c = 0; c < 4; c++) {
    auto p = ql.select<64,1>(c*64);
    w.select<64,2>(c*128)   = p & 0x0F;
    w.select<64,2>(c*128+1) = (p >> 4) & 0x0F;
}
// Dequant + dot (same for all formats)
```

Complete kernel: `assets/q4k_gemv.cpp`

---

## Q5_K Kernel (Pre-shuffled 1-bit qh)

Same as Q4_K plus 8 stride-1 writes for the 5th bit:

```cpp
// After ql unpack, add shuffled qh (stride-1!)
for (int bit = 0; bit < 8; bit++) {
    simd<uint8_t, 64> ext = (qh_data >> bit) & 1;
    simd<float, 64> ef = ext;
    weight_f.select<64, 1>(bit * 64) += ef * 16.0f;
}
```

Host pre-shuffle: `preshuffle_qh5()` — 8×8 bit-transpose within stride-8 groups.

Complete kernel: `assets/q5k_gemv.cpp`

---

## Q6_K Kernel (Pre-shuffled 2-bit qh)

Same as Q4_K plus 4 stride-1 writes for the upper 2 bits:

```cpp
// After ql unpack, add shuffled qh (stride-1!)
for (int p = 0; p < 4; p++) {
    simd<uint8_t, 128> ext = (qh_data >> (2*p)) & 3;
    simd<float, 128> ef = ext;
    weight_f.select<128, 1>(p * 128) += ef * 16.0f;
}
```

Host pre-shuffle: `preshuffle_qh6()` — 2-bit field transpose within stride-4 groups.

Complete kernel: `assets/q6k_gemv.cpp`

---

## Q8_0 Kernel (Simplest — no unpack)

Direct uint8 load → float conversion → dequant → dot:

```cpp
// Load 512 uint8 in chunks of 128
for (int c = 0; c < 4; c++) {
    simd<uint8_t, 128> raw = block_load<uint8_t, 128>(qs + row*K + k + c*128);
    weight_f.select<128, 1>(c * 128) = (simd<float, 128>)raw;
}
// Dequant + dot (same pattern)
```

Complete kernel: `assets/q8_0_gemv.cpp`
