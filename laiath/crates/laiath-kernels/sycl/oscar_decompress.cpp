// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH OSCAR Decompression SYCL Kernel (issue #528).
//
// Decompresses OSCAR INT2-packed KV to bf16 scratch for attention, applying
// the per-vector (scale, zero) and the inverse of the loaded rotation matrix.
//
// Differences from TurboQuant decompress:
//   - One kernel for K and V (OSCAR rotates both; the caller passes the
//     matching rotation matrix). TurboQuant needed separate K/V kernels
//     because its V was rotation-free uniform-affine.
//   - INT2-asym dequant: idx in 0..3 -> (idx - zero) * scale (rotated space),
//     matching reference::oscar::dequantize_int2_asym.
//   - Inverse rotation is an explicit matmul by R^T (R orthogonal) rather than
//     an inverse-FWHT butterfly: orig[i] = sum_j rotated[j] * R[i][j].
//
// This is the SIMPLE two-stage decode (decompress -> bf16 scratch -> standard
// SDP). The fused single-pass dequant-in-attention LGRF optimization (the
// query-side rotation trick that avoids materializing bf16 K) is a perf
// follow-up tracked in #528 Phase 2; this path is correct and verifiable now.
//
// Work-group mapping: 1 work-group per (head, position), HEAD_DIM work-items.
// Output is bf16 (downstream SDP sees bf16 KV, preserving the I3 invariant).

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "ffi.h"

extern sycl::queue& get_queue();

static constexpr int OSCAR_HEAD_DIM = 256;
static constexpr int INT2_PACKED_BYTES = 64;  // 256 * 2 bits / 8

// fp16 -> f32 (reads the (scale, zero) pair written by oscar_compress).
static inline float oscar_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp16 = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant16 = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp16 == 0) {
        if (mant16 == 0) {
            bits = sign;
        } else {
            uint32_t e = 1, m = mant16;
            while ((m & 0x400u) == 0) { m <<= 1; e += 1; }
            uint32_t exp32 = 127 - 15 - e + 1;
            bits = sign | (exp32 << 23) | ((m & 0x3FFu) << 13);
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
// OSCAR decompress kernel (K or V; rotation matrix selects which).
//
// Per work-group (one (head, position) vector):
//   1. Read (scale, zero) fp16 pair.
//   2. Unpack this work-item's 2-bit index (4 idx/byte).
//   3. Dequant in rotated space: rotated[lid] = (idx - zero) * scale.
//   4. SLM-publish the rotated vector.
//   5. Inverse rotation matmul: orig[lid] = sum_j rotated[j] * R[lid][j]
//      (R^T applied; R row-major so R[lid][j] is contiguous in lid's row).
//   6. Write bf16.
// ---------------------------------------------------------------------------
static void kernel_oscar_decompress(
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scale_in,
    const float* __restrict__ rotation,   // [head_dim, head_dim] row-major
    uint16_t* __restrict__ scratch_bf16,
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

    // 1. (scale, zero) pair.
    const int64_t pair_idx = ((int64_t)pos * n_heads + head) * 2;
    const float scale = oscar_f16_to_f32(scale_in[pair_idx + 0]);
    const float zero = oscar_f16_to_f32(scale_in[pair_idx + 1]);

    // 2. Unpack this element's 2-bit index (4 idx/byte).
    const uint8_t* pack_ptr =
        packed + ((int64_t)pos * n_heads + head) * INT2_PACKED_BYTES;
    const int byte_idx = lid >> 2;          // 4 indices per byte
    const int slot = lid & 0x3;             // which 2-bit slot
    const int idx = (pack_ptr[byte_idx] >> (slot * 2)) & 0x3;

    // 3. INT2-asym dequant in rotated space (matches reference::oscar).
    slm_rotated[lid] = ((float)idx - zero) * scale;
    sycl::group_barrier(item.get_group());

    // 5. Inverse rotation: orig[lid] = sum_j rotated[j] * R[lid][j].
    // R is row-major [head_dim, head_dim]; row `lid` is contiguous.
    const float* r_row = rotation + (int64_t)lid * head_dim;
    float acc = 0.0f;
    for (int j = 0; j < head_dim; ++j) {
        acc += slm_rotated[j] * r_row[j];
    }

    // 6. Write bf16.
    bfloat16 bv = static_cast<bfloat16>(acc);
    const int out_idx = (pos * n_heads + head) * head_dim + lid;
    scratch_bf16[out_idx] = sycl::bit_cast<uint16_t>(bv);
}

// ---------------------------------------------------------------------------
// FFI Entry Point — single entry for K or V.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_oscar_decompress(
    const uint8_t* packed,
    const uint16_t* scale_in,
    const float* rotation,
    uint16_t* scratch_bf16,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim)
{
    if (head_dim != OSCAR_HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress: unsupported head_dim=%d (only %d)\n",
                     head_dim, OSCAR_HEAD_DIM);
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
                    kernel_oscar_decompress(
                        packed, scale_in, rotation, scratch_bf16,
                        start_pos, end_pos, n_heads, head_dim,
                        item, slm_rotated.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] oscar_decompress unknown foreign exception\n");
        return -3;
    }
}
