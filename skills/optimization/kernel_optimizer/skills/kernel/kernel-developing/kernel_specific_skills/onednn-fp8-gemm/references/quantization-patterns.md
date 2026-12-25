# FP8 Quantization Patterns

## FP8 E4M3 Format

```
Bit layout: [sign:1][exponent:4][mantissa:3]
Exponent bias: 7
Max finite value: ±448
Min normal value: 2^(-6) ≈ 0.0156
```

### Value Interpretation
- **Zero**: exp=0, frac=0 → value = 0
- **Denormalized**: exp=0, frac≠0 → value = (-1)^s × 2^(-6) × (frac/8)
- **Normalized**: exp≠0 → value = (-1)^s × 2^(exp-7) × (1 + frac/8)

## Per-N Absmax Quantization

For weight matrix B[N, K], compute one scale per output channel (row):

```cpp
void quantize_weights_per_n(const float* B_fp32, uint8_t* B_fp8,
                             float* scales, int N, int K) {
    const float FP8_MAX = 448.0f;

    for (int n = 0; n < N; n++) {
        // Find absmax for this row
        float amax = 0.0f;
        for (int k = 0; k < K; k++) {
            float v = std::abs(B_fp32[n * K + k]);
            if (v > amax) amax = v;
        }

        // Compute scale
        float scale = (amax > 0.0f) ? (amax / FP8_MAX) : 1.0f;
        scales[n] = scale;

        // Quantize
        for (int k = 0; k < K; k++) {
            float v = B_fp32[n * K + k] / scale;
            B_fp8[n * K + k] = fp32_to_fp8_e4m3(v);
        }
    }
}
```

## FP32 → FP8 E4M3 Conversion

```cpp
static uint8_t fp32_to_fp8_e4m3(float val) {
    const float FP8_MAX = 448.0f;
    val = std::max(-FP8_MAX, std::min(FP8_MAX, val));

    uint32_t bits;
    std::memcpy(&bits, &val, 4);

    uint8_t sign = (bits >> 31) & 1;
    int32_t exp  = ((bits >> 23) & 0xFF) - 127;  // unbias FP32 exponent
    uint32_t frac = bits & 0x7FFFFF;              // 23-bit mantissa

    // Handle zero
    if (exp == -127 && frac == 0) return (uint8_t)(sign << 7);
    // Underflow
    if (exp < -9) return (uint8_t)(sign << 7);

    // FP8 E4M3: bias=7, so fp8_exp = exp + 7
    int32_t fp8_exp = exp + 7;

    // Overflow → max finite
    if (fp8_exp >= 15) {
        return (uint8_t)((sign << 7) | 0x7E);  // ±448
    }

    uint8_t fp8_frac;
    if (fp8_exp <= 0) {
        // Denormalized FP8
        int shift = 1 - fp8_exp;
        uint32_t full_frac = (1 << 23) | frac;
        full_frac >>= (shift + 20);
        fp8_frac = (uint8_t)(full_frac & 0x7);
        fp8_exp = 0;
    } else {
        // Normalized: round mantissa from 23 bits to 3 bits
        fp8_frac = (uint8_t)((frac + (1 << 19)) >> 20);
        if (fp8_frac > 7) { fp8_frac = 0; fp8_exp++; }
        if (fp8_exp >= 15) return (uint8_t)((sign << 7) | 0x7E);
    }

    return (uint8_t)((sign << 7) | (fp8_exp << 3) | fp8_frac);
}
```

## FP8 E4M3 → FP32 Conversion

```cpp
static float fp8_e4m3_to_fp32(uint8_t val) {
    uint8_t sign = (val >> 7) & 1;
    uint8_t exp  = (val >> 3) & 0xF;
    uint8_t frac = val & 0x7;

    float result;
    if (exp == 0 && frac == 0) {
        result = 0.0f;
    } else if (exp == 0) {
        // Denormalized: 2^(-6) * (frac/8)
        result = std::ldexp((float)frac / 8.0f, -6);
    } else {
        // Normalized: 2^(exp-7) * (1 + frac/8)
        result = std::ldexp(1.0f + (float)frac / 8.0f, (int)exp - 7);
    }

    return sign ? -result : result;
}
```

## ESIMD Vectorized FP8 → FP32 (Optimized)

For ESIMD kernels, use SIMD bit manipulation:

```cpp
// Input: simd<uint8_t, VEC_K> fp8_bytes
// Output: simd<float, VEC_K> f32_vec

simd<uint32_t, VEC_K> fp8_u32 = convert<uint32_t>(fp8_bytes);

// Extract fields
simd<uint32_t, VEC_K> sign_bits = (fp8_u32 >> 7) & 1;
simd<uint32_t, VEC_K> exp_bits  = (fp8_u32 >> 3) & 0xF;
simd<uint32_t, VEC_K> frac_bits = fp8_u32 & 0x7;

// Build FP32 for normalized: f32_exp = fp8_exp + 120 (= exp - 7 + 127)
simd<uint32_t, VEC_K> f32_exp = exp_bits + 120;
simd<uint32_t, VEC_K> f32_bits = (sign_bits << 31) | (f32_exp << 23) | (frac_bits << 20);
simd<float, VEC_K> f32_vec = f32_bits.template bit_cast_view<float>();

// Handle denormalized (exp=0): value = frac * 2^(-9)
simd<float, VEC_K> frac_f32 = convert<float>(frac_bits);
simd<float, VEC_K> denorm_val = frac_f32 * (1.0f / 512.0f);  // 2^(-9)

// Apply sign to denorm
simd<uint32_t, VEC_K> denorm_bits = denorm_val.template bit_cast_view<uint32_t>();
denorm_bits = denorm_bits | (sign_bits << 31);
denorm_val = denorm_bits.template bit_cast_view<float>();

// Merge: use denorm when exp==0
simd_mask<VEC_K> is_denorm = (exp_bits == 0);
f32_vec.merge(denorm_val, is_denorm);
```

## FP32 → BF16 Conversion (with rounding)

```cpp
simd<uint32_t, VEC_K> f32_as_u32 = f32_vec.template bit_cast_view<uint32_t>();

// Round to nearest even
simd<uint32_t, VEC_K> rounding = 0x7FFF + ((f32_as_u32 >> 16) & 1);
f32_as_u32 = f32_as_u32 + rounding;

// Extract upper 16 bits as BF16
simd<uint32_t, VEC_K> bf16_u32 = f32_as_u32 >> 16;
simd<uint16_t, VEC_K> bf16_vec = convert<uint16_t>(bf16_u32);
```

## Dequantization Formula

OneDNN applies scales during matmul execution:

```
C[m, n] = sum_k( A[m, k] * scale[n] * B_fp8[n, k] )
```

The scale is multiplied **after** FP8→compute_dtype conversion but **before** accumulation.

## Expected Quantization Error

| Metric | FP16 × FP16 | FP16 × FP8 |
|--------|-------------|------------|
| rel RMS error | ~0.02% | ~0.03-0.6% |
| Outliers (>10%) | 0 | ~0.1-1% |

FP8's 3 mantissa bits provide ~3.5 decimal digits of precision. Expect higher error but acceptable for inference.
