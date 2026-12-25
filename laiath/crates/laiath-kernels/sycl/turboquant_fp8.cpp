// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH TurboQuant FP8-key SYCL Kernels (k8v4 preset).
//
// FP8 (E4M3) KEY compression/decompression for the TurboQuant k8v4 KV-cache
// preset. The VALUE path is UNCHANGED from k3v4 (4-bit uniform, 128 bytes/head,
// (scale, zero) fp16 pair) and is NOT duplicated here — those kernels live in
// turboquant_compress.cpp / turboquant_decompress.cpp / turboquant_paged.cpp.
// This file is KEYS ONLY.
//
// Key compression (mirrors vLLM `turboquant_k8v4` semantics — saturating E4M3,
// NO Hadamard rotation, NO Lloyd-Max centroids):
//   1. maxabs = max_i |x_i|                       (SLM cooperative reduce)
//   2. scale  = maxabs / 448.0   (448 = E4M3_MAX, max finite E4M3 magnitude)
//      guard maxabs==0 -> scale=0, emit all-zero bytes (decompress -> zero)
//   3. store f32_to_f16(scale) -> scale_out[(start_pos+pos)*n_heads + head]
//      (1 fp16/head — IDENTICAL layout to the k3v4 K scale buffer)
//   4. per element: q = x_i / scale (0 if scale==0); byte = e4m3 saturating cast
//      -> 256 bytes/head at packed_out[((start_pos+pos)*n_heads+head)*256 + elem]
//
// Key decompression (per element):
//   f32 = e4m3_to_f32(byte) * scale; written as bf16 (static_cast<bfloat16> +
//   bit_cast<uint16_t>, the SAME store convention as turboquant_decompress.cpp).
//   NO inverse FWHT.
//
// Byte layout for the FP8 key slot (per (token, head)):
//   packed: 256 bytes (HEAD_DIM=256 elements x 1 byte E4M3, element-contiguous)
//   scale : 1 uint16_t (fp16 bitpattern of the per-vector scale)
//
// Work-group mapping: 1 work-group per (head, position), 256 work-items (one
// per dimension element). Grid: n_heads * n_positions WGs (flat) or n_heads WGs
// (paged single-position compress) / n_heads * n_positions (paged decompress).

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "ffi.h"

extern sycl::queue& get_queue();

static constexpr int HEAD_DIM = 256;
static constexpr int KEY_PACKED_BYTES_FP8 = 256;  // 256 elems * 1 byte (E4M3)
static constexpr float E4M3_MAX = 448.0f;          // max finite E4M3 magnitude
// Walsh-Hadamard normalization (matches k3v4 turboquant_paged.cpp): the
// cooperative butterfly is the UNnormalized transform H_u (entries +/-1,
// H_u*H_u^T = 256*I); a single x(1/sqrt(256))=1/16 per direction makes the
// round-trip exact (FWHT_NORM^2 = 1/256 = 1/HEAD_DIM). Applied identically on
// compress and decompress, mirroring the k3v4 K path.
static constexpr float FWHT_NORM = 1.0f / 16.0f;   // 1/sqrt(256)

// f32 -> fp16 (IEEE 754 binary16) bitpattern conversion. Round-to-nearest-even.
// Reused verbatim from turboquant_compress.cpp (lines 58-102) to store the
// per-vector scale parallel to the FP8 key payload, in the same fp16 layout as
// the k3v4 K scale.
static inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp32 = (int32_t)((u >> 23) & 0xFF) - 127;
    uint32_t mant = u & 0x7FFFFFu;

    if (exp32 == 128) {
        // Inf or NaN
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    int32_t exp16 = exp32 + 15;
    if (exp16 >= 31) {
        // Overflow -> +/-inf
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp16 <= 0) {
        // Subnormal or zero
        if (exp16 < -10) {
            return (uint16_t)sign;
        }
        mant |= 0x800000u;
        int32_t shift = 14 - exp16;
        uint32_t half_mant = mant >> shift;
        uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        // exp16 is in [-10, 0] here, so shift = 14 - exp16 is in [14, 24]: the sticky
        // mask below always has shift - 1 >= 13 bits (no shift < 2 case exists).
        uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
        if (round_bit && (sticky || (half_mant & 1u))) half_mant += 1u;
        // half_mant <= 0x400: a carry to 0x400 is the smallest normal (exp=1,
        // mant=0), so it must not be masked off to zero.
        return (uint16_t)(sign | half_mant);
    }
    // Normal
    uint32_t half_mant = mant >> 13;
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t sticky = mant & 0xFFFu;
    if (round_bit && (sticky || (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant >> 10) {
            half_mant = 0;
            exp16 += 1;
            if (exp16 >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp16 << 10) | (half_mant & 0x3FFu));
}

// fp16 (IEEE 754 binary16) -> f32. Reused verbatim from
// turboquant_decompress.cpp (lines 33-61) to read the per-vector scale.
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp16 = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant16 = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp16 == 0) {
        if (mant16 == 0) {
            bits = sign;
        } else {
            uint32_t e = 1;
            uint32_t m = mant16;
            while ((m & 0x400u) == 0) { m <<= 1; e += 1; }
            uint32_t exp32 = 127 - 15 - e + 1;
            uint32_t mant32 = (m & 0x3FFu) << 13;
            bits = sign | (exp32 << 23) | mant32;
        }
    } else if (exp16 == 31) {
        bits = sign | 0x7F800000u | (mant16 << 13);
    } else {
        uint32_t exp32 = exp16 - 15 + 127;
        uint32_t mant32 = mant16 << 13;
        bits = sign | (exp32 << 23) | mant32;
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// E4M3 manual bit round-trip (style mirrors f32_to_f16 above).
//
// E4M3 format: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits.
//   exp in [1,15], mant in [0,7]. exp_bias = 7.
//   max finite = S.1111.110 = 1.75 * 2^8 = 448.0  (S.1111.111 = NaN, no Inf).
//   smallest normal  = 2^-6  = 0.015625        (exp=1, mant=0)
//   smallest subnormal = 2^-9 = 0.001953125    (exp=0, mant=1)  [2^-6 * 2^-3]
// Saturating cast: overflow clamps to +/-448 (NEVER produce NaN/Inf — matches
// vLLM's saturating FP8 cast). Round-to-nearest-even. Tiny values flush to the
// nearest subnormal / zero.
//
// We implement this manually (NOT via a native E4M3 device type): the manual
// helper is needed for the CPU reference anyway, and a single shared formula
// guarantees the GPU kernel and the CPU reference agree bit-for-bit. It also
// sidesteps any uncertainty over whether
// sycl::ext::oneapi::experimental::float_e4m3 is usable in device code on this
// toolchain.
// ---------------------------------------------------------------------------

static constexpr uint32_t E4M3_EXP_BIAS = 7;

// f32 -> E4M3 byte (saturating, round-to-nearest-even).
static inline uint8_t f32_to_e4m3_saturating(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint8_t sign = (uint8_t)((u >> 24) & 0x80u);  // E4M3 sign bit in bit 7
    uint32_t abs_bits = u & 0x7FFFFFFFu;

    // NaN input -> saturate to max finite (caller never feeds NaN, but be safe
    // and avoid emitting the E4M3 NaN pattern S.1111.111).
    if (abs_bits >= 0x7F800000u) {
        return (uint8_t)(sign | 0x7Eu);  // +/-448 (exp=15, mant=6)
    }

    int32_t exp32 = (int32_t)((abs_bits >> 23) & 0xFFu) - 127;  // unbiased f32 exp
    uint32_t mant32 = abs_bits & 0x7FFFFFu;                     // 23-bit mantissa

    // Zero / underflow far below smallest subnormal.
    if (abs_bits == 0) {
        return sign;  // +/-0
    }

    // E4M3 biased exponent range is [0, 15]. Normals use exp in [1, 15];
    // exp=15 is valid for mant in [0, 6] (max finite = 1.75 * 2^8 = 448 at
    // exp=15, mant=6). exp=15, mant=7 is the lone NaN code (S.1111.111).
    int32_t e4m3_exp = exp32 + (int32_t)E4M3_EXP_BIAS;  // biased E4M3 exponent

    if (e4m3_exp > 15) {
        // Exponent above the representable range -> saturate to +/-448.
        return (uint8_t)(sign | 0x7Eu);  // S.1111.110 = 448
    }

    if (e4m3_exp <= 0) {
        // Subnormal region (E4M3 biased exp == 0) or flush-to-zero.
        // Value = mant/8 * 2^-6 with an implicit-leading-1 added back.
        // Reconstruct the full significand (1.mant32) then shift to the
        // subnormal grid (3 fractional bits at scale 2^-6).
        // The subnormal step is 2^-9; representable subnormal magnitudes are
        // k * 2^-9 for k in [0,7].
        // Shift amount: we need (1.mant) * 2^exp32 expressed as k * 2^-9.
        //   k = round( (1.mant) * 2^(exp32 + 9) )
        // (1.mant) in [1,2): full = (1<<23) | mant32, representing value
        // full * 2^-23. So value = full * 2^(exp32-23); k = value * 2^9 =
        // full * 2^(exp32-23+9) = full * 2^(exp32-14).
        uint32_t full = (1u << 23) | mant32;
        int32_t shift = 14 - exp32;  // right shift to land on the 2^-9 grid
        if (shift > 31) {
            return sign;  // far below smallest subnormal -> +/-0
        }
        uint32_t k;
        if (shift <= 0) {
            // Shouldn't happen for e4m3_exp<=0, but guard: value too large for
            // subnormal grid -> smallest normal handled by normal path. Clamp.
            k = full << (uint32_t)(-shift);
        } else {
            uint32_t base = full >> shift;
            uint32_t round_bit = (full >> (shift - 1)) & 1u;
            uint32_t sticky = (shift >= 2) ? (full & ((1u << (shift - 1)) - 1u)) : 0u;
            k = base;
            if (round_bit && (sticky || (base & 1u))) k += 1u;
        }
        if (k == 0) {
            return sign;  // rounds to +/-0
        }
        if (k >= 8) {
            // Rounded up out of the subnormal range into the smallest normal:
            // exp=1, mant=0 (value 2^-6). k==8 means 8*2^-9 = 2^-6.
            return (uint8_t)(sign | (1u << 3));  // exp=1, mant=0
        }
        return (uint8_t)(sign | (k & 0x7u));  // exp=0 (subnormal), mant=k
    }

    // Normal region: 1 <= e4m3_exp <= 15 (exp=15 valid for mant in [0,6]).
    // Mantissa: take top 3 bits of the f32 23-bit mantissa, round-to-nearest-even.
    uint32_t mant3 = mant32 >> 20;             // top 3 bits
    uint32_t round_bit = (mant32 >> 19) & 1u;  // next bit
    uint32_t sticky = mant32 & 0x7FFFFu;       // remaining 19 bits
    if (round_bit && (sticky || (mant3 & 1u))) {
        mant3 += 1u;
        if (mant3 >> 3) {
            // Mantissa overflow -> bump exponent.
            mant3 = 0;
            e4m3_exp += 1;
            if (e4m3_exp > 15) {
                // Rounded up past the max exponent -> saturate to +/-448.
                return (uint8_t)(sign | 0x7Eu);
            }
        }
    }
    // At e4m3_exp == 15, mant=7 is the NaN code — saturate to 448 (mant=6).
    if (e4m3_exp == 15 && mant3 == 7u) {
        return (uint8_t)(sign | 0x7Eu);  // saturate (avoid NaN encoding)
    }
    return (uint8_t)(sign | ((uint32_t)e4m3_exp << 3) | (mant3 & 0x7u));
}

// E4M3 byte -> f32.
static inline float e4m3_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)b & 0x80u) << 24;  // -> f32 sign bit
    uint32_t exp4 = ((uint32_t)b >> 3) & 0xFu;
    uint32_t mant3 = (uint32_t)b & 0x7u;
    uint32_t bits;
    if (exp4 == 0) {
        if (mant3 == 0) {
            bits = sign;  // +/-0
        } else {
            // Subnormal: value = mant3 * 2^-9 = mant3/8 * 2^-6.
            // Normalize into an f32 normal.
            uint32_t e = 0;
            uint32_t m = mant3;
            while ((m & 0x8u) == 0) { m <<= 1; e += 1; }
            // Now m has its leading 1 in bit 3 (value range [8,15] -> 1.xxx).
            // Unbiased exponent: smallest normal exp is -6; each leading-zero
            // shift lowers it by 1 more. mant3's implicit scale is 2^-9 for the
            // unit place at bit 0; after normalizing, exponent = -6 - e.
            int32_t unbiased = -6 - (int32_t)e;
            uint32_t exp32 = (uint32_t)(unbiased + 127);
            uint32_t mant32 = (m & 0x7u) << 20;  // drop the leading 1 (bit 3)
            bits = sign | (exp32 << 23) | mant32;
        }
    } else {
        // Normal: value = 1.mant3 * 2^(exp4 - 7).
        int32_t unbiased = (int32_t)exp4 - (int32_t)E4M3_EXP_BIAS;
        uint32_t exp32 = (uint32_t)(unbiased + 127);
        uint32_t mant32 = mant3 << 20;
        bits = sign | (exp32 << 23) | mant32;
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// FP8 Key Compression Kernel (flat)
// ---------------------------------------------------------------------------

static void kernel_turboquant_compress_keys_fp8(
    const float* __restrict__ src,
    uint8_t* __restrict__ packed_out,
    uint16_t* __restrict__ scale_out,
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_data,
    float* __restrict__ slm_reduce)
{
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);

    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;

    // Load source f32 element into SLM for the cooperative FWHT.
    const int src_idx = pos_offset * kv_stride + head * head_dim + lid;
    slm_data[lid] = src[src_idx];
    sycl::group_barrier(item.get_group());

    // 8-stage Walsh-Hadamard butterfly (copied from k3v4 compress).
    for (int stride = 1; stride < HEAD_DIM; stride <<= 1) {
        float my_val = slm_data[lid];
        int partner = lid ^ stride;
        float partner_val = slm_data[partner];
        sycl::group_barrier(item.get_group());
        if (lid & stride) {
            slm_data[lid] = partner_val - my_val;
        } else {
            slm_data[lid] = my_val + partner_val;
        }
        sycl::group_barrier(item.get_group());
    }
    const float rotated = slm_data[lid] * FWHT_NORM;

    // Cooperative max-abs reduce over the ROTATED values (outlier energy is now
    // spread across all 256 dims so the per-vector scale is not outlier-pinned).
    slm_reduce[lid] = sycl::fabs(rotated);
    sycl::group_barrier(item.get_group());
    for (int s = HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float a = slm_reduce[lid];
            float b = slm_reduce[lid + s];
            slm_reduce[lid] = (a > b) ? a : b;
        }
        sycl::group_barrier(item.get_group());
    }
    const float maxabs = slm_reduce[0];

    // scale = maxabs / E4M3_MAX. Guard maxabs==0 -> scale=0, emit all-zero.
    const float scale = (maxabs > 0.0f) ? (maxabs / E4M3_MAX) : 0.0f;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    // lid 0 writes the fp16 scale (1 u16/head — same layout as k3v4 K scale).
    if (lid == 0) {
        const int64_t scale_idx = (int64_t)(start_pos + pos_offset) * n_heads + head;
        scale_out[scale_idx] = f32_to_f16(scale);
    }

    // Quantize the rotated element to one E4M3 byte. 256 work-items, 1 byte each.
    const float q = (scale > 0.0f) ? (rotated * inv_scale) : 0.0f;
    const uint8_t byte = (scale > 0.0f) ? f32_to_e4m3_saturating(q) : (uint8_t)0;

    uint8_t* out_ptr = packed_out +
        ((int64_t)(start_pos + pos_offset) * n_heads + head) * KEY_PACKED_BYTES_FP8;
    out_ptr[lid] = byte;
}

// ---------------------------------------------------------------------------
// FP8 Key Decompression Kernel (flat)
// ---------------------------------------------------------------------------

static void kernel_turboquant_decompress_keys_fp8(
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scale_in,
    uint16_t* __restrict__ scratch_bf16,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_data)
{
    using sycl::ext::oneapi::bfloat16;

    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int n_positions = end_pos - start_pos;
    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;
    const int pos = start_pos + pos_offset;

    const int64_t scale_idx = (int64_t)pos * n_heads + head;
    const float scale = f16_to_f32(scale_in[scale_idx]);

    const uint8_t* pack_ptr =
        packed + ((int64_t)pos * n_heads + head) * KEY_PACKED_BYTES_FP8;
    const uint8_t byte = pack_ptr[lid];

    // Reconstruct the rotated element, then inverse-FWHT (same butterfly +
    // x FWHT_NORM as compress; Hadamard is self-inverse up to 1/HEAD_DIM).
    const float val = e4m3_to_f32(byte) * scale;
    slm_data[lid] = val;
    sycl::group_barrier(item.get_group());

    for (int stride = 1; stride < HEAD_DIM; stride <<= 1) {
        float my_val = slm_data[lid];
        int partner = lid ^ stride;
        float partner_val = slm_data[partner];
        sycl::group_barrier(item.get_group());
        if (lid & stride) {
            slm_data[lid] = partner_val - my_val;
        } else {
            slm_data[lid] = my_val + partner_val;
        }
        sycl::group_barrier(item.get_group());
    }
    const float result = slm_data[lid] * FWHT_NORM;

    bfloat16 bv = static_cast<bfloat16>(result);
    const int out_idx = (pos * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// FP8 Key Compression Kernel (paged, single position)
// ---------------------------------------------------------------------------

static void kernel_turboquant_compress_keys_fp8_paged(
    const float* __restrict__ src,
    uint8_t* __restrict__ packed_pool,
    uint16_t* __restrict__ scale_pool,
    const int32_t* __restrict__ block_table,
    int page_size,
    int pos,
    int n_heads,
    int head_dim,
    int kv_stride,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_data,
    float* __restrict__ slm_reduce)
{
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int head = gid;

    const int src_idx = head * head_dim + lid;
    slm_data[lid] = src[src_idx];
    sycl::group_barrier(item.get_group());

    // 8-stage Walsh-Hadamard butterfly (copied from k3v4 compress).
    for (int stride = 1; stride < HEAD_DIM; stride <<= 1) {
        float my_val = slm_data[lid];
        int partner = lid ^ stride;
        float partner_val = slm_data[partner];
        sycl::group_barrier(item.get_group());
        if (lid & stride) {
            slm_data[lid] = partner_val - my_val;
        } else {
            slm_data[lid] = my_val + partner_val;
        }
        sycl::group_barrier(item.get_group());
    }
    const float rotated = slm_data[lid] * FWHT_NORM;

    // Max-abs reduce over the ROTATED values.
    slm_reduce[lid] = sycl::fabs(rotated);
    sycl::group_barrier(item.get_group());
    for (int s = HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float a = slm_reduce[lid];
            float b = slm_reduce[lid + s];
            slm_reduce[lid] = (a > b) ? a : b;
        }
        sycl::group_barrier(item.get_group());
    }
    const float maxabs = slm_reduce[0];
    const float scale = (maxabs > 0.0f) ? (maxabs / E4M3_MAX) : 0.0f;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    // Resolve paged address.
    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    const int32_t blk_id = block_table[page];
    const int64_t physical_row = (int64_t)blk_id * page_size + slot;

    if (lid == 0) {
        scale_pool[physical_row * n_heads + head] = f32_to_f16(scale);
    }

    const float q = (scale > 0.0f) ? (rotated * inv_scale) : 0.0f;
    const uint8_t byte = (scale > 0.0f) ? f32_to_e4m3_saturating(q) : (uint8_t)0;

    uint8_t* out_ptr =
        packed_pool + (physical_row * n_heads + head) * KEY_PACKED_BYTES_FP8;
    out_ptr[lid] = byte;
}

// ---------------------------------------------------------------------------
// FP8 Key Decompression Kernel (paged, range [start_pos, end_pos))
// ---------------------------------------------------------------------------

static void kernel_turboquant_decompress_keys_fp8_paged(
    const uint8_t* __restrict__ packed_pool,
    const uint16_t* __restrict__ scale_pool,
    const int32_t* __restrict__ block_table,
    uint16_t* __restrict__ scratch_bf16,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_data)
{
    using sycl::ext::oneapi::bfloat16;
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int n_positions = end_pos - start_pos;
    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;
    const int pos = start_pos + pos_offset;

    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    const int32_t blk_id = block_table[page];
    const int64_t physical_row = (int64_t)blk_id * page_size + slot;

    const float scale = f16_to_f32(scale_pool[physical_row * n_heads + head]);
    const uint8_t* pack_ptr =
        packed_pool + (physical_row * n_heads + head) * KEY_PACKED_BYTES_FP8;
    const uint8_t byte = pack_ptr[lid];

    // Reconstruct the rotated element, then inverse-FWHT (same butterfly +
    // x FWHT_NORM as compress).
    const float val = e4m3_to_f32(byte) * scale;
    slm_data[lid] = val;
    sycl::group_barrier(item.get_group());

    for (int stride = 1; stride < HEAD_DIM; stride <<= 1) {
        float my_val = slm_data[lid];
        int partner = lid ^ stride;
        float partner_val = slm_data[partner];
        sycl::group_barrier(item.get_group());
        if (lid & stride) {
            slm_data[lid] = partner_val - my_val;
        } else {
            slm_data[lid] = my_val + partner_val;
        }
        sycl::group_barrier(item.get_group());
    }
    const float result = slm_data[lid] * FWHT_NORM;

    bfloat16 bv = static_cast<bfloat16>(result);
    const int out_idx = (pos_offset * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// FFI Entry Points
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_turboquant_compress_keys_fp8(
    const float* src,
    uint8_t* packed_out,
    uint16_t* scale_out,
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8: unsupported head_dim=%d\n", head_dim);
        return -2;
    }
    if (n_positions <= 0) return 0;

    try {
        auto& q = get_queue();
        const int n_work_groups = n_heads * n_positions;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_data(HEAD_DIM, h);
            sycl::local_accessor<float, 1> slm_reduce(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(
                    static_cast<size_t>(n_work_groups) * HEAD_DIM,
                    HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_compress_keys_fp8(
                        src, packed_out, scale_out,
                        start_pos, n_positions, n_heads, head_dim, kv_stride,
                        item,
                        slm_data.get_pointer(),
                        slm_reduce.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_turboquant_decompress_keys_fp8(
    const uint8_t* packed,
    const uint16_t* scale_in,
    uint16_t* scratch_bf16,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8: unsupported head_dim=%d (expected %d)\n",
                     head_dim, HEAD_DIM);
        return -2;
    }
    if (end_pos <= start_pos) return 0;

    try {
        auto& q = get_queue();
        const int n_positions = end_pos - start_pos;
        const int n_work_groups = n_heads * n_positions;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_data(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(
                    static_cast<size_t>(n_work_groups) * HEAD_DIM,
                    HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_decompress_keys_fp8(
                        packed, scale_in, scratch_bf16,
                        start_pos, end_pos, n_heads, head_dim,
                        item,
                        slm_data.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_turboquant_compress_keys_fp8_paged(
    const float* src,
    uint8_t* packed_pool,
    uint16_t* scale_pool,
    const int32_t* block_table,
    int n_blocks_per_session,
    int page_size,
    int pos,
    int n_heads,
    int head_dim,
    int kv_stride)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8_paged: unsupported head_dim=%d\n", head_dim);
        return -2;
    }
    if (page_size <= 0 || n_blocks_per_session <= 0) return -2;
    if (pos < 0) return -3;
    const int page = pos / page_size;
    if (page >= n_blocks_per_session) return -4;

    try {
        auto& q = get_queue();
        const int n_work_groups = n_heads;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_data(HEAD_DIM, h);
            sycl::local_accessor<float, 1> slm_reduce(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * HEAD_DIM, HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_compress_keys_fp8_paged(
                        src, packed_pool, scale_pool, block_table,
                        page_size, pos, n_heads, head_dim, kv_stride,
                        item,
                        slm_data.get_pointer(),
                        slm_reduce.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_fp8_paged unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_turboquant_decompress_keys_fp8_paged(
    const uint8_t* packed_pool,
    const uint16_t* scale_pool,
    const int32_t* block_table,
    uint16_t* scratch_bf16,
    int n_blocks_per_session,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8_paged: unsupported head_dim=%d\n", head_dim);
        return -2;
    }
    if (end_pos <= start_pos) return 0;
    if (page_size <= 0 || n_blocks_per_session <= 0) return -2;
    const int last_page = (end_pos - 1) / page_size;
    if (last_page >= n_blocks_per_session) return -4;

    try {
        auto& q = get_queue();
        const int n_positions = end_pos - start_pos;
        const int n_work_groups = n_heads * n_positions;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_data(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * HEAD_DIM, HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_decompress_keys_fp8_paged(
                        packed_pool, scale_pool, block_table, scratch_bf16,
                        page_size, start_pos, end_pos, n_heads, head_dim,
                        item,
                        slm_data.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_fp8_paged unknown foreign exception\n");
        return -3;
    }
}
