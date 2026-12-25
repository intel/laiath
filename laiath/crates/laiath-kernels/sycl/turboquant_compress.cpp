// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH TurboQuant Compression SYCL Kernels (issue #481 adaptive variant).
//
// Compresses f32 KV projection outputs into TurboQuant packed format with
// per-vector RMS-based scale.
//
// Key compression: f32 -> forward FWHT rotation -> per-vector RMS scale ->
//   normalize by scale -> nearest-centroid (3-bit) -> pack + write fp16 scale
// Value compression: f32 -> per-vector min/max -> uniform 4-bit quantize
//   (idx = round((val - vmin) / vscale), vscale = (vmax - vmin) / 15) ->
//   pack 2 idx/byte + write fp16 (scale, zero) pair
//
// Why per-vector RMS scale: the Lloyd-Max centroids are tuned for input
// sigma = 1/sqrt(256) = 0.0625, but LAIATH feeds RMSNorm-then-RoPE output
// of fa_k/fa_v with per-element sigma ~1.5 (24x off). Without rescaling
// ~92% of post-FWHT K elements saturate to the outermost centroids; the
// quantizer effectively becomes 1-bit. Per-vector RMS scale renormalizes
// each (head, position) vector to the centroids' design point.
//
// Work-group mapping: 1 work-group per (head, position), 256 work-items per
// group (one per dimension element). Grid: n_heads * n_positions WGs.
//
// Input layout:  src [n_positions, kv_stride] f32 where kv_stride = n_heads * head_dim.
// Output layout: packed [pos][head][PACKED_BYTES] u8.
//                scale  [pos][head] uint16_t (fp16 bitpattern).

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "ffi.h"

extern sycl::queue& get_queue();

static constexpr int HEAD_DIM = 256;
static constexpr int KEY_PACKED_BYTES = 96;     // 256 * 3 bits = 96 bytes
static constexpr int VALUE_PACKED_BYTES = 128;  // 256 * 4 bits = 128 bytes (k3v4 uniform)
static constexpr float FWHT_NORM = 1.0f / 16.0f;  // 1/sqrt(256)

// Lloyd-Max boundaries for N(0, 1/256). After RMS-normalizing the input
// to sigma=1/16 these match the actual distribution and the quantizer
// achieves design-point cos_sim (~0.98 for keys, ~0.94 for values).
static constexpr float BOUNDARY_3BIT_0 = -1.09172798861877071e-01f;
static constexpr float BOUNDARY_3BIT_1 = -6.55882975210270586e-02f;
static constexpr float BOUNDARY_3BIT_2 = -3.12696594636423034e-02f;
static constexpr float BOUNDARY_3BIT_3 =  0.0f;
static constexpr float BOUNDARY_3BIT_4 =  3.12696594636422825e-02f;
static constexpr float BOUNDARY_3BIT_5 =  6.55882975210270724e-02f;
static constexpr float BOUNDARY_3BIT_6 =  1.09172798861877141e-01f;

// Lloyd-Max design point sigma. Adaptive scale = rms(input) / ASSUMED_SIGMA.
static constexpr float ASSUMED_SIGMA = 1.0f / 16.0f;

// f32 -> fp16 (IEEE 754 binary16) bitpattern conversion. Round-to-nearest-even.
// Used to pack per-vector scale into 2 bytes for storage parallel to the
// quantized K/V payload. Overflow saturates to +/-inf, underflow flushes to
// subnormal or zero. Adequate for scales in [6.1e-5, 6.5e4].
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
        // Add implicit leading 1 then shift
        mant |= 0x800000u;
        int32_t shift = 14 - exp16;
        uint32_t half_mant = mant >> shift;
        // Round-to-nearest-even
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

// ---------------------------------------------------------------------------
// Key Compression Kernel (adaptive)
//
// Per work-group: compresses one (head, position) vector of 256 dimensions.
//   1. Load f32 source element into SLM
//   2. Forward FWHT (8 butterfly stages with barriers)
//   3. Normalize by 1/sqrt(256)
//   4. SLM reduction: per-vector sum-of-squares -> RMS
//   5. scale = RMS / ASSUMED_SIGMA   (lid 0 stores fp16 scale to scale_out)
//   6. Each work-item quantizes rotated/scale to 3-bit index against
//      hardcoded Lloyd-Max boundaries (no boundary lookup needed)
//   7. Store index in SLM, pack cooperatively
// ---------------------------------------------------------------------------

static inline uint8_t quantize_3bit(float v) {
    if (v < BOUNDARY_3BIT_0) return 0;
    if (v < BOUNDARY_3BIT_1) return 1;
    if (v < BOUNDARY_3BIT_2) return 2;
    if (v < BOUNDARY_3BIT_3) return 3;
    if (v < BOUNDARY_3BIT_4) return 4;
    if (v < BOUNDARY_3BIT_5) return 5;
    if (v < BOUNDARY_3BIT_6) return 6;
    return 7;
}

static void kernel_turboquant_compress_keys(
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
    float* __restrict__ slm_reduce,
    uint8_t* __restrict__ slm_indices)
{
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);

    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;

    // 1. Load source f32 element into SLM for FWHT
    const int src_idx = pos_offset * kv_stride + head * head_dim + lid;
    slm_data[lid] = src[src_idx];
    sycl::group_barrier(item.get_group());

    // 2. Forward Fast Walsh-Hadamard Transform (8 butterfly stages)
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

    // 3. Normalize
    float rotated = slm_data[lid] * FWHT_NORM;

    // 4. Per-vector RMS reduction in SLM
    slm_reduce[lid] = rotated * rotated;
    sycl::group_barrier(item.get_group());
    for (int s = HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            slm_reduce[lid] += slm_reduce[lid + s];
        }
        sycl::group_barrier(item.get_group());
    }
    // slm_reduce[0] now holds sum of rotated^2.
    float rms = sycl::sqrt(slm_reduce[0] / (float)HEAD_DIM);

    // 5. scale = RMS / ASSUMED_SIGMA. Guard against zero RMS (e.g. masked
    // tokens) — store scale=0 and emit zero indices; decompressor reconstructs
    // as all-zero.
    float scale = (rms > 0.0f) ? (rms / ASSUMED_SIGMA) : 0.0f;
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    // lid 0 writes the fp16 scale.
    if (lid == 0) {
        const int64_t scale_idx = (int64_t)(start_pos + pos_offset) * n_heads + head;
        scale_out[scale_idx] = f32_to_f16(scale);
    }

    // 6. Quantize rotated * inv_scale to 3-bit index.
    uint8_t idx = (scale > 0.0f) ? quantize_3bit(rotated * inv_scale) : (uint8_t)3; // mid-bin if zero
    slm_indices[lid] = idx;
    sycl::group_barrier(item.get_group());

    // 7. Pack 3-bit indices into 96 bytes. First 96 work-items each write 1 output byte.
    if (lid < KEY_PACKED_BYTES) {
        uint8_t* out_ptr = packed_out +
            ((int64_t)(start_pos + pos_offset) * n_heads + head) * KEY_PACKED_BYTES;

        const int bit_start = lid * 8;
        const int bit_end = bit_start + 8;
        uint8_t byte_val = 0;

        int first_elem = bit_start / 3;
        // lid < KEY_PACKED_BYTES bounds last_elem to HEAD_DIM - 1 (compile-time check).
        static_assert(KEY_PACKED_BYTES * 8 <= HEAD_DIM * 3,
                      "packed key bytes must not extend past the last 3-bit index");
        int last_elem = (bit_end - 1) / 3;

        for (int e = first_elem; e <= last_elem; e++) {
            int elem_bit_start = e * 3;
            uint8_t val = slm_indices[e];
            int overlap_start = (elem_bit_start > bit_start) ? elem_bit_start : bit_start;
            int overlap_end_raw = elem_bit_start + 3;
            int overlap_end = (overlap_end_raw < bit_end) ? overlap_end_raw : bit_end;
            if (overlap_start >= overlap_end) continue;

            int val_shift = overlap_start - elem_bit_start;
            int byte_shift = overlap_start - bit_start;
            int n_bits = overlap_end - overlap_start;
            uint8_t mask = (uint8_t)((1 << n_bits) - 1);
            byte_val |= ((val >> val_shift) & mask) << byte_shift;
        }

        out_ptr[lid] = byte_val;
    }
}

// ---------------------------------------------------------------------------
// Value Compression Kernel (k3v4 uniform 4-bit, vLLM-aligned)
//
// Algorithm (mirrors vLLM `_store_quantized_value` VQB=4 path):
//   1. SLM cooperative min/max reduce over 256 elements
//   2. scale = (max - min) / 15  (15 = 2^4 - 1)
//   3. idx = clamp(round((val - min) / scale), 0, 15)
//   4. Pack 2 idx/byte (low nibble = even, high nibble = odd) -> 128 bytes
//   5. Store fp16(scale) and fp16(min) at scale_out[2*scale_idx + {0,1}]
// ---------------------------------------------------------------------------

static void kernel_turboquant_compress_values(
    const float* __restrict__ src,
    uint8_t* __restrict__ packed_out,
    uint16_t* __restrict__ scale_out,    // [2 * (n_pos * n_heads)] : (scale, zero) pairs
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_reduce,
    uint8_t* __restrict__ slm_indices)
{
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);

    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;

    // Read source f32
    const int src_idx = pos_offset * kv_stride + head * head_dim + lid;
    float val = src[src_idx];

    // Cooperative max reduce
    slm_reduce[lid] = val;
    sycl::group_barrier(item.get_group());
    for (int s = HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float a = slm_reduce[lid];
            float b = slm_reduce[lid + s];
            slm_reduce[lid] = (a > b) ? a : b;
        }
        sycl::group_barrier(item.get_group());
    }
    float vmax = slm_reduce[0];
    sycl::group_barrier(item.get_group());

    // Cooperative min reduce
    slm_reduce[lid] = val;
    sycl::group_barrier(item.get_group());
    for (int s = HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float a = slm_reduce[lid];
            float b = slm_reduce[lid + s];
            slm_reduce[lid] = (a < b) ? a : b;
        }
        sycl::group_barrier(item.get_group());
    }
    float vmin = slm_reduce[0];
    sycl::group_barrier(item.get_group());

    // Uniform scale
    float scale = (vmax - vmin) / 15.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    float inv_scale = 1.0f / scale;

    // Quantize and pack
    int q = (int)((val - vmin) * inv_scale + 0.5f);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    slm_indices[lid] = (uint8_t)q;
    sycl::group_barrier(item.get_group());

    if (lid == 0) {
        const int64_t scale_pair_idx =
            ((int64_t)(start_pos + pos_offset) * n_heads + head) * 2;
        scale_out[scale_pair_idx + 0] = f32_to_f16(scale);
        scale_out[scale_pair_idx + 1] = f32_to_f16(vmin);
    }

    // Pack 2 indices per byte (low nibble = even-indexed elem, high = odd).
    // 128 work-items each write 1 byte; pair lid*2 + lid*2+1.
    if (lid < VALUE_PACKED_BYTES) {
        uint8_t* out_ptr = packed_out +
            ((int64_t)(start_pos + pos_offset) * n_heads + head) * VALUE_PACKED_BYTES;
        int base_elem = lid * 2;
        uint8_t byte_val = (uint8_t)((slm_indices[base_elem] & 0x0F)
                                  | ((slm_indices[base_elem + 1] & 0x0F) << 4));
        out_ptr[lid] = byte_val;
    }
}

// ---------------------------------------------------------------------------
// FFI Entry Points
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_turboquant_compress_keys(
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
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys: unsupported head_dim=%d\n", head_dim);
        return -2;
    }
    if (n_positions <= 0) return 0;

    try {
        auto& q = get_queue();
        const int n_work_groups = n_heads * n_positions;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_data(HEAD_DIM, h);
            sycl::local_accessor<float, 1> slm_reduce(HEAD_DIM, h);
            sycl::local_accessor<uint8_t, 1> slm_indices(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(
                    static_cast<size_t>(n_work_groups) * HEAD_DIM,
                    HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_compress_keys(
                        src, packed_out, scale_out,
                        start_pos, n_positions, n_heads, head_dim, kv_stride,
                        item,
                        slm_data.get_pointer(),
                        slm_reduce.get_pointer(),
                        slm_indices.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_turboquant_compress_values(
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
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values: unsupported head_dim=%d\n", head_dim);
        return -2;
    }
    if (n_positions <= 0) return 0;

    try {
        auto& q = get_queue();
        const int n_work_groups = n_heads * n_positions;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_reduce(HEAD_DIM, h);
            sycl::local_accessor<uint8_t, 1> slm_indices(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(
                    static_cast<size_t>(n_work_groups) * HEAD_DIM,
                    HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_compress_values(
                        src, packed_out, scale_out,
                        start_pos, n_positions, n_heads, head_dim, kv_stride,
                        item,
                        slm_reduce.get_pointer(),
                        slm_indices.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values unknown foreign exception\n");
        return -3;
    }
}
