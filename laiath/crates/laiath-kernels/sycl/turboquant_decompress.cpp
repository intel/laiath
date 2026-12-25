// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH TurboQuant Decompression SYCL Kernels (issue #481 adaptive variant).
//
// Decompresses TurboQuant packed KV cache to bf16 scratch buffers for
// attention computation, applying the per-vector fp16 scale stored alongside
// the packed indices.
//
// Key decompression: 3-bit indices -> centroid -> * scale -> inverse FWHT -> bf16
// Value decompression: 4-bit indices (k3v4 uniform) -> idx * v_scale + v_zero -> bf16
//
// Work-group mapping: 1 work-group per (head, position), 256 work-items.
// Preserves I3 invariant: output is bf16 (downstream SDP still sees bf16 KV).

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

extern sycl::queue& get_queue();

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

static constexpr int HEAD_DIM = 256;
static constexpr int KEY_PACKED_BYTES = 96;
static constexpr int VALUE_PACKED_BYTES = 128;  // k3v4: 4-bit uniform, 2 idx/byte
static constexpr int NUM_KEY_CENTROIDS = 8;
static constexpr float FWHT_NORM = 1.0f / 16.0f;

// fp16 (IEEE 754 binary16) -> f32 conversion. Used to read the per-vector
// scale stored by the compressor.
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp16 = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant16 = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp16 == 0) {
        if (mant16 == 0) {
            bits = sign;
        } else {
            // Subnormal: normalize
            uint32_t e = 1;
            uint32_t m = mant16;
            while ((m & 0x400u) == 0) { m <<= 1; e += 1; }
            uint32_t exp32 = 127 - 15 - e + 1;
            uint32_t mant32 = (m & 0x3FFu) << 13;
            bits = sign | (exp32 << 23) | mant32;
        }
    } else if (exp16 == 31) {
        // Inf or NaN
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
// Key Decompression Kernel (adaptive)
// ---------------------------------------------------------------------------

static void kernel_turboquant_decompress_keys(
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scale_in,
    uint16_t* __restrict__ scratch_bf16,
    const float* __restrict__ centroids,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_centroids,
    float* __restrict__ slm_data)
{
    using sycl::ext::oneapi::bfloat16;

    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int n_positions = end_pos - start_pos;
    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;
    const int pos = start_pos + pos_offset;

    if (lid < NUM_KEY_CENTROIDS) {
        slm_centroids[lid] = centroids[lid];
    }
    sycl::group_barrier(item.get_group());

    // Read per-vector fp16 scale from scale_in[pos][head].
    const int64_t scale_idx = (int64_t)pos * n_heads + head;
    const float scale = f16_to_f32(scale_in[scale_idx]);

    const uint8_t* pack_ptr = packed + ((int64_t)pos * n_heads + head) * KEY_PACKED_BYTES;

    const int bit_pos = lid * 3;
    const int byte_idx = bit_pos / 8;
    const int bit_offset = bit_pos % 8;
    uint32_t raw = (uint32_t)pack_ptr[byte_idx];
    if (byte_idx + 1 < KEY_PACKED_BYTES) {
        raw |= ((uint32_t)pack_ptr[byte_idx + 1]) << 8;
    }
    const int idx = (raw >> bit_offset) & 0x7;

    // centroid lookup, then apply per-vector scale.
    float val = slm_centroids[idx] * scale;
    slm_data[lid] = val;
    sycl::group_barrier(item.get_group());

    // Inverse FWHT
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

    float result = slm_data[lid] * FWHT_NORM;
    bfloat16 bv = static_cast<bfloat16>(result);
    const int out_idx = (pos * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// Value Decompression Kernel (k3v4 uniform 4-bit, vLLM-aligned)
// scale_in: 2 fp16 per (token, head) — (scale, zero) pair.
// val = idx * scale + zero
// ---------------------------------------------------------------------------

static void kernel_turboquant_decompress_values(
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scale_in,
    uint16_t* __restrict__ scratch_bf16,
    const float* __restrict__ /*centroids*/,    // unused (kept for ABI)
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim,
    const sycl::nd_item<1>& item)
{
    using sycl::ext::oneapi::bfloat16;

    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int n_positions = end_pos - start_pos;
    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;
    const int pos = start_pos + pos_offset;

    // Read per-vector fp16 (scale, zero) pair.
    const int64_t scale_pair_idx = ((int64_t)pos * n_heads + head) * 2;
    const float scale = f16_to_f32(scale_in[scale_pair_idx + 0]);
    const float zero  = f16_to_f32(scale_in[scale_pair_idx + 1]);

    // Unpack 4-bit idx (2 per byte): low nibble = even-indexed elem.
    const uint8_t* pack_ptr = packed + ((int64_t)pos * n_heads + head) * VALUE_PACKED_BYTES;
    const int byte_idx = lid >> 1;
    const uint8_t byte = pack_ptr[byte_idx];
    const int idx = (lid & 1) ? (byte >> 4) : (byte & 0x0F);

    float val = (float)idx * scale + zero;
    bfloat16 bv = static_cast<bfloat16>(val);
    const int out_idx = (pos * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// FFI Entry Points
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_turboquant_decompress_keys(
    const uint8_t* packed,
    const uint16_t* scale_in,
    uint16_t* scratch_bf16,
    const float* centroids,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys: unsupported head_dim=%d (expected %d)\n",
                     head_dim, HEAD_DIM);
        return -2;
    }
    if (end_pos <= start_pos) return 0;

    try {
        auto& q = get_queue();
        const int n_positions = end_pos - start_pos;
        const int n_work_groups = n_heads * n_positions;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_centroids(NUM_KEY_CENTROIDS, h);
            sycl::local_accessor<float, 1> slm_data(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(
                    static_cast<size_t>(n_work_groups) * HEAD_DIM,
                    HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_decompress_keys(
                        packed, scale_in, scratch_bf16, centroids,
                        start_pos, end_pos, n_heads, head_dim,
                        item,
                        slm_centroids.get_pointer(),
                        slm_data.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_turboquant_decompress_values(
    const uint8_t* packed,
    const uint16_t* scale_in,
    uint16_t* scratch_bf16,
    const float* centroids,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values: unsupported head_dim=%d (expected %d)\n",
                     head_dim, HEAD_DIM);
        return -2;
    }
    if (end_pos <= start_pos) return 0;

    try {
        auto& q = get_queue();
        const int n_positions = end_pos - start_pos;
        const int n_work_groups = n_heads * n_positions;

        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(
                    static_cast<size_t>(n_work_groups) * HEAD_DIM,
                    HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_decompress_values(
                        packed, scale_in, scratch_bf16, centroids,
                        start_pos, end_pos, n_heads, head_dim,
                        item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values unknown foreign exception\n");
        return -3;
    }
}
