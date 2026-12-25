// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH TurboQuant Paged SYCL Kernels (issue #481 adaptive variant).
//
// Paged variants of TurboQuant compress/decompress kernels. Same algorithm
// as the flat variants in turboquant_compress.cpp / turboquant_decompress.cpp;
// only the address resolution differs (block_table indirection).
//
// Per-vector RMS-based scale stored in a parallel scale_pool sized
// [n_blocks * page_size, n_heads] uint16_t (fp16 bitpattern), addressed by
// the same physical_row as the packed payload.
//
// Paged address resolution (per-layer buffers):
//   page = pos / page_size
//   slot = pos % page_size
//   blk_id = block_table[page]
//   physical_row = blk_id * page_size + slot
//   packed_ptr = pool + (physical_row * n_heads + head) * PACKED_BYTES
//   scale_ptr  = scale_pool + (physical_row * n_heads + head)

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "ffi.h"

extern sycl::queue& get_queue();

static constexpr int HEAD_DIM = 256;
static constexpr int KEY_PACKED_BYTES = 96;
static constexpr int VALUE_PACKED_BYTES = 128;  // k3v4: 4-bit uniform, 2 idx/byte
static constexpr int NUM_KEY_CENTROIDS = 8;
static constexpr float FWHT_NORM = 1.0f / 16.0f;
static constexpr float ASSUMED_SIGMA = 1.0f / 16.0f;

static constexpr float BOUNDARY_3BIT_0 = -1.09172798861877071e-01f;
static constexpr float BOUNDARY_3BIT_1 = -6.55882975210270586e-02f;
static constexpr float BOUNDARY_3BIT_2 = -3.12696594636423034e-02f;
static constexpr float BOUNDARY_3BIT_3 =  0.0f;
static constexpr float BOUNDARY_3BIT_4 =  3.12696594636422825e-02f;
static constexpr float BOUNDARY_3BIT_5 =  6.55882975210270724e-02f;
static constexpr float BOUNDARY_3BIT_6 =  1.09172798861877141e-01f;

// Same fp16 helpers as flat compress.
static inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp32 = (int32_t)((u >> 23) & 0xFF) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp32 == 128) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    int32_t exp16 = exp32 + 15;
    if (exp16 >= 31) return (uint16_t)(sign | 0x7C00u);
    if (exp16 <= 0) {
        if (exp16 < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int32_t shift = 14 - exp16;
        uint32_t half_mant = mant >> shift;
        uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        // exp16 in [-10, 0] here, so shift is in [14, 24]: the sticky mask is always valid.
        uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
        if (round_bit && (sticky || (half_mant & 1u))) half_mant += 1u;
        // half_mant <= 0x400: a carry to 0x400 is the smallest normal (exp=1,
        // mant=0), so it must not be masked off to zero.
        return (uint16_t)(sign | half_mant);
    }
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

// ---------------------------------------------------------------------------
// Key Compression Kernel (Paged, adaptive)
// ---------------------------------------------------------------------------

static void kernel_turboquant_compress_keys_paged(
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
    float* __restrict__ slm_reduce,
    uint8_t* __restrict__ slm_indices)
{
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int head = gid;

    const int src_idx = head * head_dim + lid;
    slm_data[lid] = src[src_idx];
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

    float rotated = slm_data[lid] * FWHT_NORM;

    slm_reduce[lid] = rotated * rotated;
    sycl::group_barrier(item.get_group());
    for (int s = HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) slm_reduce[lid] += slm_reduce[lid + s];
        sycl::group_barrier(item.get_group());
    }
    float rms = sycl::sqrt(slm_reduce[0] / (float)HEAD_DIM);
    float scale = (rms > 0.0f) ? (rms / ASSUMED_SIGMA) : 0.0f;
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    // Resolve paged address.
    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    const int32_t blk_id = block_table[page];
    const int64_t physical_row = (int64_t)blk_id * page_size + slot;

    if (lid == 0) {
        scale_pool[physical_row * n_heads + head] = f32_to_f16(scale);
    }

    uint8_t idx = (scale > 0.0f) ? quantize_3bit(rotated * inv_scale) : (uint8_t)3;
    slm_indices[lid] = idx;
    sycl::group_barrier(item.get_group());

    if (lid < KEY_PACKED_BYTES) {
        uint8_t* out_ptr = packed_pool + (physical_row * n_heads + head) * KEY_PACKED_BYTES;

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
// Value Compression Kernel (Paged, k3v4 uniform 4-bit)
// scale_pool: 2 fp16 per (token, head) — (scale, zero) pair.
// ---------------------------------------------------------------------------

static void kernel_turboquant_compress_values_paged(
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
    float* __restrict__ slm_reduce,
    uint8_t* __restrict__ slm_indices)
{
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int head = gid;

    const int src_idx = head * head_dim + lid;
    float val = src[src_idx];

    // Cooperative max reduce
    slm_reduce[lid] = val;
    sycl::group_barrier(item.get_group());
    for (int s = HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float a = slm_reduce[lid]; float b = slm_reduce[lid + s];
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
            float a = slm_reduce[lid]; float b = slm_reduce[lid + s];
            slm_reduce[lid] = (a < b) ? a : b;
        }
        sycl::group_barrier(item.get_group());
    }
    float vmin = slm_reduce[0];
    sycl::group_barrier(item.get_group());

    float scale = (vmax - vmin) / 15.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    float inv_scale = 1.0f / scale;

    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    const int32_t blk_id = block_table[page];
    const int64_t physical_row = (int64_t)blk_id * page_size + slot;

    if (lid == 0) {
        const int64_t scale_pair_idx = (physical_row * n_heads + head) * 2;
        scale_pool[scale_pair_idx + 0] = f32_to_f16(scale);
        scale_pool[scale_pair_idx + 1] = f32_to_f16(vmin);
    }

    int q = (int)((val - vmin) * inv_scale + 0.5f);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    slm_indices[lid] = (uint8_t)q;
    sycl::group_barrier(item.get_group());

    // 128 bytes, 2 idx/byte
    if (lid < VALUE_PACKED_BYTES) {
        uint8_t* out_ptr = packed_pool + (physical_row * n_heads + head) * VALUE_PACKED_BYTES;
        int base_elem = lid * 2;
        uint8_t byte_val = (uint8_t)((slm_indices[base_elem] & 0x0F)
                                  | ((slm_indices[base_elem + 1] & 0x0F) << 4));
        out_ptr[lid] = byte_val;
    }
}

// ---------------------------------------------------------------------------
// Key Decompression Kernel (Paged, adaptive)
// ---------------------------------------------------------------------------

static void kernel_turboquant_decompress_keys_paged(
    const uint8_t* __restrict__ packed_pool,
    const uint16_t* __restrict__ scale_pool,
    const int32_t* __restrict__ block_table,
    uint16_t* __restrict__ scratch_bf16,
    const float* __restrict__ centroids,
    int page_size,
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

    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    const int32_t blk_id = block_table[page];
    const int64_t physical_row = (int64_t)blk_id * page_size + slot;

    const float scale = f16_to_f32(scale_pool[physical_row * n_heads + head]);
    const uint8_t* pack_ptr = packed_pool + (physical_row * n_heads + head) * KEY_PACKED_BYTES;

    const int bit_pos = lid * 3;
    const int byte_idx = bit_pos / 8;
    const int bit_offset = bit_pos % 8;
    uint32_t raw = (uint32_t)pack_ptr[byte_idx];
    if (byte_idx + 1 < KEY_PACKED_BYTES) {
        raw |= ((uint32_t)pack_ptr[byte_idx + 1]) << 8;
    }
    const int idx = (raw >> bit_offset) & 0x7;

    float val = slm_centroids[idx] * scale;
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

    float result = slm_data[lid] * FWHT_NORM;
    bfloat16 bv = static_cast<bfloat16>(result);
    const int out_idx = (pos_offset * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// Value Decompression Kernel (Paged, adaptive)
// ---------------------------------------------------------------------------

static void kernel_turboquant_decompress_values_paged(
    const uint8_t* __restrict__ packed_pool,
    const uint16_t* __restrict__ scale_pool,    // (scale, zero) fp16 pair per (token,head)
    const int32_t* __restrict__ block_table,
    uint16_t* __restrict__ scratch_bf16,
    const float* __restrict__ /*centroids*/,    // unused for V (k3v4 uniform)
    int page_size,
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

    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    const int32_t blk_id = block_table[page];
    const int64_t physical_row = (int64_t)blk_id * page_size + slot;

    const int64_t scale_pair_idx = (physical_row * n_heads + head) * 2;
    const float scale = f16_to_f32(scale_pool[scale_pair_idx + 0]);
    const float zero  = f16_to_f32(scale_pool[scale_pair_idx + 1]);

    // Unpack 4-bit idx (2 per byte): low nibble = even-indexed elem.
    const uint8_t* pack_ptr = packed_pool + (physical_row * n_heads + head) * VALUE_PACKED_BYTES;
    const int byte_idx = lid >> 1;
    const uint8_t byte = pack_ptr[byte_idx];
    const int idx = (lid & 1) ? (byte >> 4) : (byte & 0x0F);

    float val = (float)idx * scale + zero;
    bfloat16 bv = static_cast<bfloat16>(val);
    const int out_idx = (pos_offset * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// FFI Entry Points
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_turboquant_compress_keys_paged(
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
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_paged: unsupported head_dim=%d\n", head_dim);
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
            sycl::local_accessor<uint8_t, 1> slm_indices(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * HEAD_DIM, HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_compress_keys_paged(
                        src, packed_pool, scale_pool, block_table,
                        page_size, pos, n_heads, head_dim, kv_stride,
                        item,
                        slm_data.get_pointer(),
                        slm_reduce.get_pointer(),
                        slm_indices.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_keys_paged unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_turboquant_compress_values_paged(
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
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values_paged: unsupported head_dim=%d\n", head_dim);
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
            sycl::local_accessor<float, 1> slm_reduce(HEAD_DIM, h);
            sycl::local_accessor<uint8_t, 1> slm_indices(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * HEAD_DIM, HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_compress_values_paged(
                        src, packed_pool, scale_pool, block_table,
                        page_size, pos, n_heads, head_dim, kv_stride,
                        item,
                        slm_reduce.get_pointer(),
                        slm_indices.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_compress_values_paged unknown foreign exception\n");
        return -3;
    }
}


extern "C" LAIATH_API
int laiath_turboquant_decompress_keys_paged(
    const uint8_t* packed_pool,
    const uint16_t* scale_pool,
    const int32_t* block_table,
    uint16_t* scratch_bf16,
    const float* centroids,
    int n_blocks_per_session,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_paged: unsupported head_dim=%d\n", head_dim);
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
            sycl::local_accessor<float, 1> slm_centroids(NUM_KEY_CENTROIDS, h);
            sycl::local_accessor<float, 1> slm_data(HEAD_DIM, h);

            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * HEAD_DIM, HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_decompress_keys_paged(
                        packed_pool, scale_pool, block_table, scratch_bf16, centroids,
                        page_size, start_pos, end_pos, n_heads, head_dim,
                        item,
                        slm_centroids.get_pointer(),
                        slm_data.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_keys_paged unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_turboquant_decompress_values_paged(
    const uint8_t* packed_pool,
    const uint16_t* scale_pool,
    const int32_t* block_table,
    uint16_t* scratch_bf16,
    const float* centroids,
    int n_blocks_per_session,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values_paged: unsupported head_dim=%d\n", head_dim);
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
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * HEAD_DIM, HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_turboquant_decompress_values_paged(
                        packed_pool, scale_pool, block_table, scratch_bf16, centroids,
                        page_size, start_pos, end_pos, n_heads, head_dim,
                        item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] turboquant_decompress_values_paged unknown foreign exception\n");
        return -3;
    }
}
