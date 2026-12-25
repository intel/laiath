// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH OSCAR Compression SYCL Kernels (issue #528).
//
// OSCAR = Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache
// Quantization (arXiv 2605.17757).
//
// Difference from TurboQuant compress (the two substantive changes):
//   1. Rotation: TurboQuant applies a FIXED Fast Walsh-Hadamard Transform
//      (implicit butterfly, no matrix load). OSCAR applies a DATA-DERIVED,
//      per-layer, per-{K,V} orthogonal rotation matrix R (head_dim x head_dim,
//      loaded from the offline-computed .pt). Here that is an explicit
//      `out[i] = sum_j x[j] * R[j][i]` matmul, R passed in as `rotation`.
//   2. Quantizer: TurboQuant uses 3-bit Lloyd-Max (K) / 4-bit uniform (V).
//      OSCAR uses asymmetric INT2 (4 levels, max_quant_val=3) for BOTH K and V,
//      per-vector min/max -> scale/zero, exactly matching the CPU reference in
//      laiath-model reference::oscar::simulate_int2_asym_f64.
//
// Unlike TurboQuant (K rotated, V uniform), OSCAR rotates BOTH K and V with
// their OWN rotation matrices. So K and V share one kernel here, parameterized
// by the rotation pointer.
//
// Work-group mapping: 1 work-group per (head, position), HEAD_DIM work-items.
// Grid: n_heads * n_positions WGs.
//
// Input layout:  src      [n_positions, kv_stride] f32, kv_stride = n_heads*head_dim
//                rotation [head_dim, head_dim] f32 (row-major; out[i]=sum_j x[j]*R[j][i])
// Output layout: packed   [pos][head][INT2_PACKED_BYTES] u8 (4 idx/byte)
//                scale    [pos][head][2] uint16_t fp16 (scale, zero) pair
//
// Parity oracle: reference::oscar in laiath-model. The SYCL output must match
// the f64 reference within tolerance (see oscar.rs parity test).

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "ffi.h"

extern sycl::queue& get_queue();

static constexpr int OSCAR_HEAD_DIM = 256;
// INT2: 4 levels, 2 bits/elem -> 256 * 2 / 8 = 64 bytes/vector.
static constexpr int INT2_PACKED_BYTES = 64;
static constexpr float MAX_QUANT_VAL = 3.0f;

// f32 -> fp16 (IEEE binary16) bitpattern, round-to-nearest-even. Identical to
// the helper in turboquant_compress.cpp; duplicated here to keep OSCAR's
// translation unit self-contained (no cross-TU dependency on TQ internals).
static inline uint16_t oscar_f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp32 = (int32_t)((u >> 23) & 0xFF) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp32 == 128) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    int32_t exp16 = exp32 + 15;
    if (exp16 >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp16 <= 0) {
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
// OSCAR compress kernel (one kernel for K and V; rotation matrix selects which)
//
// Per work-group (one (head, position) vector of HEAD_DIM dims):
//   1. Load f32 source element into SLM.
//   2. Rotation matmul: rotated[i] = sum_j src[j] * R[j][i]. Each work-item i
//      computes one output element by reading the full src vector from SLM and
//      column i of R from global memory.
//   3. SLM min/max reduction over the rotated vector.
//   4. scale = (max - min) / 3 (clamped); zero = -min / scale.
//      lid 0 writes fp16 (scale, zero).
//   5. Each work-item quantizes: q = clamp(round(rotated/scale + zero), 0, 3).
//   6. Cooperative pack: 4 indices/byte -> 64 bytes.
// ---------------------------------------------------------------------------
static void kernel_oscar_compress(
    const float* __restrict__ src,
    const float* __restrict__ rotation,   // [head_dim, head_dim] row-major
    uint8_t* __restrict__ packed_out,
    uint16_t* __restrict__ scale_out,      // [2 * (n_pos*n_heads)] (scale,zero) pairs
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride,
    const sycl::nd_item<1>& item,
    float* __restrict__ slm_src,
    float* __restrict__ slm_rotated,
    float* __restrict__ slm_reduce,
    uint8_t* __restrict__ slm_indices)
{
    const int lid = item.get_local_id(0);
    const int gid = item.get_group(0);
    const int head = gid / n_positions;
    const int pos_offset = gid % n_positions;

    // 1. Load source vector into SLM.
    const int src_idx = pos_offset * kv_stride + head * head_dim + lid;
    slm_src[lid] = src[src_idx];
    sycl::group_barrier(item.get_group());

    // 2. Rotation matmul: rotated[lid] = sum_j src[j] * R[j][lid].
    // Column `lid` of R is strided by head_dim in row-major storage.
    float acc = 0.0f;
    for (int j = 0; j < head_dim; ++j) {
        acc += slm_src[j] * rotation[j * head_dim + lid];
    }
    slm_rotated[lid] = acc;
    sycl::group_barrier(item.get_group());

    // 3. Cooperative max then min reduction over the rotated vector.
    slm_reduce[lid] = acc;
    sycl::group_barrier(item.get_group());
    for (int s = OSCAR_HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float a = slm_reduce[lid], b = slm_reduce[lid + s];
            slm_reduce[lid] = (a > b) ? a : b;
        }
        sycl::group_barrier(item.get_group());
    }
    float vmax = slm_reduce[0];
    sycl::group_barrier(item.get_group());

    slm_reduce[lid] = acc;
    sycl::group_barrier(item.get_group());
    for (int s = OSCAR_HEAD_DIM / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float a = slm_reduce[lid], b = slm_reduce[lid + s];
            slm_reduce[lid] = (a < b) ? a : b;
        }
        sycl::group_barrier(item.get_group());
    }
    float vmin = slm_reduce[0];
    sycl::group_barrier(item.get_group());

    // 4. scale/zero (matches reference::oscar::quantize_int2_asym_indices).
    float scale = (vmax - vmin);
    scale = (scale > 1e-8f) ? (scale / MAX_QUANT_VAL) : (1e-8f / MAX_QUANT_VAL);
    float inv_scale = 1.0f / scale;
    float zero = -vmin * inv_scale;

    if (lid == 0) {
        const int64_t pair_idx = ((int64_t)(start_pos + pos_offset) * n_heads + head) * 2;
        scale_out[pair_idx + 0] = oscar_f32_to_f16(scale);
        scale_out[pair_idx + 1] = oscar_f32_to_f16(zero);
    }

    // 5. Quantize: q = clamp(floor(rotated*inv_scale + zero + 0.5), 0, 3).
    float qf = sycl::floor(acc * inv_scale + zero + 0.5f);
    qf = sycl::fmax(0.0f, sycl::fmin(MAX_QUANT_VAL, qf));
    slm_indices[lid] = (uint8_t)qf;
    sycl::group_barrier(item.get_group());

    // 6. Pack 4 indices/byte -> 64 bytes. First 64 work-items each write 1 byte.
    if (lid < INT2_PACKED_BYTES) {
        uint8_t* out_ptr = packed_out +
            ((int64_t)(start_pos + pos_offset) * n_heads + head) * INT2_PACKED_BYTES;
        int base = lid * 4;
        uint8_t byte_val = (uint8_t)((slm_indices[base + 0] & 0x3)
                                  | ((slm_indices[base + 1] & 0x3) << 2)
                                  | ((slm_indices[base + 2] & 0x3) << 4)
                                  | ((slm_indices[base + 3] & 0x3) << 6));
        out_ptr[lid] = byte_val;
    }
}

// ---------------------------------------------------------------------------
// FFI Entry Point — single entry for K or V; caller passes the matching
// rotation matrix and output buffers. Mirrors the turboquant_compress FFI shape.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_oscar_compress(
    const float* src,
    const float* rotation,
    uint8_t* packed_out,
    uint16_t* scale_out,
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride)
{
    if (head_dim != OSCAR_HEAD_DIM) {
        std::fprintf(stderr, "[LAIATH] oscar_compress: unsupported head_dim=%d (only %d)\n",
                     head_dim, OSCAR_HEAD_DIM);
        return -2;
    }
    if (n_positions <= 0) return 0;
    try {
        auto& q = get_queue();
        const int n_work_groups = n_heads * n_positions;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm_src(OSCAR_HEAD_DIM, h);
            sycl::local_accessor<float, 1> slm_rotated(OSCAR_HEAD_DIM, h);
            sycl::local_accessor<float, 1> slm_reduce(OSCAR_HEAD_DIM, h);
            sycl::local_accessor<uint8_t, 1> slm_indices(OSCAR_HEAD_DIM, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_work_groups) * OSCAR_HEAD_DIM, OSCAR_HEAD_DIM),
                [=](sycl::nd_item<1> item) {
                    kernel_oscar_compress(
                        src, rotation, packed_out, scale_out,
                        start_pos, n_positions, n_heads, head_dim, kv_stride,
                        item,
                        slm_src.get_pointer(), slm_rotated.get_pointer(),
                        slm_reduce.get_pointer(), slm_indices.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_compress error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] oscar_compress error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] oscar_compress unknown foreign exception\n");
        return -3;
    }
}
