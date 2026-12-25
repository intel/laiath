// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH OSCAR Paged SYCL Kernels (issue #528).
//
// Paged variants of the OSCAR INT2 compress/decompress kernels. Same math as
// the flat variants in oscar_compress.cpp / oscar_decompress.cpp; only the
// address resolution differs (block_table indirection), mirroring
// turboquant_paged.cpp so OSCAR writes/reads the SAME physical slots the
// radix tree + scheduler expect.
//
// Paged address resolution (per-layer pools):
//   page = pos / page_size
//   slot = pos % page_size
//   blk_id = block_table[page]
//   physical_row = blk_id * page_size + slot
//   packed_ptr = pool + (physical_row * n_heads + head) * INT2_PACKED_BYTES
//   scale_ptr  = scale_pool + (physical_row * n_heads + head) * 2   (scale,zero)
//
// Compress is single-pos (the decode-step write shape, matching the TQ paged
// compress signature). Decompress is a [start_pos, end_pos) range to bf16
// scratch for the standard SDP path.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "ffi.h"

extern sycl::queue& get_queue();

static constexpr int OSCAR_HEAD_DIM = 256;
static constexpr int INT2_PACKED_BYTES = 64;
static constexpr float MAX_QUANT_VAL = 3.0f;

static inline uint16_t oscar_f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp32 = (int32_t)((u >> 23) & 0xFF) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp32 == 128) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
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
        if (half_mant >> 10) { half_mant = 0; exp16 += 1; if (exp16 >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp16 << 10) | (half_mant & 0x3FFu));
}

static inline float oscar_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp16 = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant16 = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp16 == 0) {
        if (mant16 == 0) { bits = sign; }
        else {
            uint32_t e = 1, m = mant16;
            while ((m & 0x400u) == 0) { m <<= 1; e += 1; }
            bits = sign | ((127 - 15 - e + 1) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp16 == 31) {
        bits = sign | 0x7F800000u | (mant16 << 13);
    } else {
        bits = sign | ((exp16 - 15 + 127) << 23) | (mant16 << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Paged compress (single pos). src: [n_heads, head_dim] for this pos.
// ---------------------------------------------------------------------------
static void kernel_oscar_compress_paged(
    const float* __restrict__ src,
    const float* __restrict__ rotation,
    uint8_t* __restrict__ packed_pool,
    uint16_t* __restrict__ scale_pool,
    const int32_t* __restrict__ block_table,
    int page_size,
    int pos,
    int n_heads,
    int head_dim,
    int kv_stride,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_src,
    float* __restrict__ slm_reduce,
    uint8_t* __restrict__ slm_indices)
{
    const int lid = item.get_local_id(0);
    const int head = item.get_group(0);  // one WG per head (single pos)

    const int src_idx = head * head_dim + lid;
    slm_src[lid] = src[src_idx];
    sycl::group_barrier(item.get_group());

    // Rotation matmul: rotated[lid] = sum_j src[j] * R[j][lid].
    float acc = 0.0f;
    for (int j = 0; j < head_dim; ++j) {
        acc += slm_src[j] * rotation[j * head_dim + lid];
    }
    sycl::group_barrier(item.get_group());

    // min/max reduce.
    slm_reduce[lid] = acc;
    sycl::group_barrier(item.get_group());
    for (int s = OSCAR_HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) { float a = slm_reduce[lid], b = slm_reduce[lid + s]; slm_reduce[lid] = (a > b) ? a : b; }
        sycl::group_barrier(item.get_group());
    }
    float vmax = slm_reduce[0];
    sycl::group_barrier(item.get_group());
    slm_reduce[lid] = acc;
    sycl::group_barrier(item.get_group());
    for (int s = OSCAR_HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) { float a = slm_reduce[lid], b = slm_reduce[lid + s]; slm_reduce[lid] = (a < b) ? a : b; }
        sycl::group_barrier(item.get_group());
    }
    float vmin = slm_reduce[0];
    sycl::group_barrier(item.get_group());

    float scale = (vmax - vmin);
    scale = (scale > 1e-8f) ? (scale / MAX_QUANT_VAL) : (1e-8f / MAX_QUANT_VAL);
    float inv_scale = 1.0f / scale;
    float zero = -vmin * inv_scale;

    // Resolve paged physical row.
    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    const int32_t blk_id = block_table[page];
    const int64_t physical_row = (int64_t)blk_id * page_size + slot;

    if (lid == 0) {
        const int64_t pair_idx = (physical_row * n_heads + head) * 2;
        scale_pool[pair_idx + 0] = oscar_f32_to_f16(scale);
        scale_pool[pair_idx + 1] = oscar_f32_to_f16(zero);
    }

    float qf = sycl::floor(acc * inv_scale + zero + 0.5f);
    qf = sycl::fmax(0.0f, sycl::fmin(MAX_QUANT_VAL, qf));
    slm_indices[lid] = (uint8_t)qf;
    sycl::group_barrier(item.get_group());

    if (lid < INT2_PACKED_BYTES) {
        uint8_t* out_ptr = packed_pool + (physical_row * n_heads + head) * INT2_PACKED_BYTES;
        int base = lid * 4;
        out_ptr[lid] = (uint8_t)((slm_indices[base + 0] & 0x3)
                              | ((slm_indices[base + 1] & 0x3) << 2)
                              | ((slm_indices[base + 2] & 0x3) << 4)
                              | ((slm_indices[base + 3] & 0x3) << 6));
    }
    (void)kv_stride;
}

// ---------------------------------------------------------------------------
// Paged decompress ([start_pos, end_pos)).
// ---------------------------------------------------------------------------
static void kernel_oscar_decompress_paged(
    const uint8_t* __restrict__ packed_pool,
    const uint16_t* __restrict__ scale_pool,
    const int32_t* __restrict__ block_table,
    const float* __restrict__ rotation,
    uint16_t* __restrict__ scratch_bf16,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_rotated)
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

    const int64_t pair_idx = (physical_row * n_heads + head) * 2;
    const float scale = oscar_f16_to_f32(scale_pool[pair_idx + 0]);
    const float zero = oscar_f16_to_f32(scale_pool[pair_idx + 1]);

    const uint8_t* pack_ptr = packed_pool + (physical_row * n_heads + head) * INT2_PACKED_BYTES;
    const int byte_idx = lid >> 2;
    const int slot2 = lid & 0x3;
    const int idx = (pack_ptr[byte_idx] >> (slot2 * 2)) & 0x3;

    slm_rotated[lid] = ((float)idx - zero) * scale;
    sycl::group_barrier(item.get_group());

    const float* r_row = rotation + (int64_t)lid * head_dim;
    float acc = 0.0f;
    for (int j = 0; j < head_dim; ++j) acc += slm_rotated[j] * r_row[j];

    bfloat16 bv = static_cast<bfloat16>(acc);
    // scratch is laid out [pos_offset, head, head_dim] for the SDP consumer.
    const int out_idx = (pos_offset * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// FFI Entry Points
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_oscar_compress_paged(
    const float* src,
    const float* rotation,
    uint8_t* packed_pool,
    uint16_t* scale_pool,
    const int32_t* block_table,
    int page_size,
    int pos,
    int n_heads,
    int head_dim,
    int kv_stride)
{
    if (head_dim != OSCAR_HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] oscar_compress_paged: unsupported head_dim=%d\n", head_dim);
        return -2;
    }
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_src(OSCAR_HEAD_DIM, h);
            sycl::local_accessor<float, 1> slm_reduce(OSCAR_HEAD_DIM, h);
            sycl::local_accessor<uint8_t, 1> slm_indices(OSCAR_HEAD_DIM, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_heads) * OSCAR_HEAD_DIM, OSCAR_HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_oscar_compress_paged(
                        src, rotation, packed_pool, scale_pool, block_table,
                        page_size, pos, n_heads, head_dim, kv_stride,
                        item, slm_src.get_pointer(), slm_reduce.get_pointer(),
                        slm_indices.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_compress_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_compress_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] oscar_compress_paged unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_oscar_decompress_paged(
    const uint8_t* packed_pool,
    const uint16_t* scale_pool,
    const int32_t* block_table,
    const float* rotation,
    uint16_t* scratch_bf16,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != OSCAR_HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress_paged: unsupported head_dim=%d\n", head_dim);
        return -2;
    }
    if (end_pos <= start_pos) return 0;
    try {
        auto& q = get_queue();
        const int n_positions = end_pos - start_pos;
        const int n_work_groups = n_heads * n_positions;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_rotated(OSCAR_HEAD_DIM, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * OSCAR_HEAD_DIM, OSCAR_HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_oscar_decompress_paged(
                        packed_pool, scale_pool, block_table, rotation, scratch_bf16,
                        page_size, start_pos, end_pos, n_heads, head_dim,
                        item, slm_rotated.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress_paged unknown foreign exception\n");
        return -3;
    }
}
