// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD blockwise-1024 normalized signed FWHT (forward + inverse) with a fused
// forward-only `gdn_v_grouped` permute. Kernel K3.
//
// Skills: S-104 intel-esimd-base, S-107 intel-gpu-kernel-opt.
//
// One ESIMD thread = one (row, 1024-block) pair; the whole block lives in that
// thread's registers (simd<float,1024> = 64 GRF) and the FWHT is intra-thread.
// Work-group = one row (local = nblocks). No SLM. A single work-group barrier
// exists only in the PERM instantiation (gather -> compute -> barrier -> store).
//
//   forward : [permute] -> * signs -> FWHT (h = 1..512 ascending) -> * (1/32)
//   inverse :                         FWHT (h = 1..512 ascending) -> * (1/32) -> * signs
//
// Extend-first rationale (why this is a new entry and not an extension of
// turboquant_compress.cpp): the only other FWHT in the crate is fused into the
// KV compress kernel (RMS reduction + Lloyd-Max quantize + bit pack), is plain
// SYCL with one work-item per element and 8 SLM round trips / work-group
// barriers, and has a compile-time HEAD_DIM = 256 that is load-bearing for its
// quantizer tables. A 1024-point in-register ESIMD FWHT needs no SLM and no
// barrier for every non-permuted call.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include <exception>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace {

constexpr int HAD_BLOCK = 1024;

// Butterfly stage with stride H >= 16 on a 1024-float register vector.
template <int H>
inline void had_stage_wide(simd<float, HAD_BLOCK>& v)
{
    static_assert(H >= 16 && H <= 512, "wide stage stride");
    #pragma unroll
    for (int base = 0; base < HAD_BLOCK; base += 2 * H) {
        #pragma unroll
        for (int o = 0; o < H; o += 16) {
            simd<float, 16> a = v.template select<16, 1>(base + o);
            simd<float, 16> b = v.template select<16, 1>(base + o + H);
            v.template select<16, 1>(base + o)     = a + b;
            v.template select<16, 1>(base + o + H) = a - b;
        }
    }
}

// Butterfly stage with stride H in {1,2,4,8}, per 32-float sub-vector.
template <int H>
inline void had_stage_narrow(simd<float, HAD_BLOCK>& v)
{
    static_assert(H == 1 || H == 2 || H == 4 || H == 8, "narrow stage stride");
    constexpr int ROWS = 32 / (2 * H);
    #pragma unroll
    for (int c = 0; c < 32; c++) {
        auto s = v.template select<32, 1>(32 * c);
        auto m = s.template bit_cast_view<float, ROWS, 2 * H>();
        simd<float, 16> a = m.template select<ROWS, 1, H, 1>(0, 0).read();
        simd<float, 16> b = m.template select<ROWS, 1, H, 1>(0, H).read();
        m.template select<ROWS, 1, H, 1>(0, 0) = a + b;
        m.template select<ROWS, 1, H, 1>(0, H) = a - b;
    }
}

inline void had_fwht_1024(simd<float, HAD_BLOCK>& v)
{
    had_stage_narrow<1>(v);
    had_stage_narrow<2>(v);
    had_stage_narrow<4>(v);
    had_stage_narrow<8>(v);
    had_stage_wide<16>(v);
    had_stage_wide<32>(v);
    had_stage_wide<64>(v);
    had_stage_wide<128>(v);
    had_stage_wide<256>(v);
    had_stage_wide<512>(v);
}

// One (row, block) unit of work. Reads `src`, writes `dst`; `src == dst` is the
// in-place form (non-PERM: each thread stores only the block it loaded; PERM:
// the barrier orders every gather of the row before any store). Partially
// overlapping src/dst ranges are rejected at the entry point.
template <int BLOCK, bool INV, bool PERM>
inline void hadamard_row_block(const float* src, float* dst, const float* signs, int width,
                               size_t row, int b,
                               int perm_hd, int perm_nk, int perm_rep)
{
    static_assert(BLOCK == 1024 && BLOCK % 64 == 0, "BLOCK must be 1024");
    static_assert(!(INV && PERM), "inverse + permute is never instantiated");

    const float* srow = src + row * (size_t)width;
    float* drow       = dst + row * (size_t)width;
    const int boff = BLOCK * b;
    simd<float, BLOCK> v;

    // (L) load. The loops that load two 64-float vectors per chunk (x and signs,
    // or gate / up / signs in the fused kernel) are `#pragma nounroll`: unrolled,
    // the scheduler hoists every sign load next to the 64-GRF block and the
    // kernel spills to scratch (576 B / 1216 B / 5248 B at 128 GRF, PTL AOT);
    // a spilling kernel launched behind another kernel on PTL faulted (V2) or
    // never ended (V1) at m=1 (kernel-debug-handoff-3.json). Rolled, the
    // chunk index is a runtime register offset into `v` and nothing spills.
    // Per element the arithmetic (x * s, FWHT, * 1/32) is unchanged.
    if constexpr (PERM) {
        #pragma unroll
        for (int t = 0; t < BLOCK / 16; t++) {
            int j0  = boff + 16 * t;
            int c   = j0 / perm_hd;
            int off = j0 % perm_hd;
            int kk  = c / perm_rep;
            int rr  = c % perm_rep;
            int i0  = (kk + perm_nk * rr) * perm_hd + off;
            v.template select<16, 1>(16 * t) =
                block_load<float, 16>(srow + i0, properties{alignment<16>});
        }
    } else if constexpr (INV) {
        #pragma unroll
        for (int k = 0; k < BLOCK / 64; k++) {
            v.template select<64, 1>(64 * k) =
                block_load<float, 64>(srow + boff + 64 * k, properties{alignment<16>});
        }
    } else {
        // forward, non-permuted: load and sign in one rolled loop
        #pragma nounroll
        for (int k = 0; k < BLOCK / 64; k++) {
            simd<float, 64> x =
                block_load<float, 64>(srow + boff + 64 * k, properties{alignment<16>});
            simd<float, 64> s =
                block_load<float, 64>(signs + boff + 64 * k, properties{alignment<16>});
            v.template select<64, 1>(64 * k) = x * s;
        }
    }

    // (S) forward, permuted: sign before FWHT
    if constexpr (PERM) {
        #pragma nounroll
        for (int k = 0; k < BLOCK / 64; k++) {
            simd<float, 64> s =
                block_load<float, 64>(signs + boff + 64 * k, properties{alignment<16>});
            v.template select<64, 1>(64 * k) *= s;
        }
    }

    // (W) FWHT, (N) normalize once
    had_fwht_1024(v);
    #pragma unroll
    for (int k = 0; k < BLOCK / 64; k++) {
        v.template select<64, 1>(64 * k) *= (1.0f / 32.0f);
    }

    // (S) inverse: sign after scale
    if constexpr (INV) {
        #pragma unroll
        for (int k = 0; k < BLOCK / 64; k++) {
            simd<float, 64> s =
                block_load<float, 64>(signs + boff + 64 * k, properties{alignment<16>});
            v.template select<64, 1>(64 * k) *= s;
        }
    }

    // PERM: every thread of the row finished loading + computing before any store.
    if constexpr (PERM) {
        barrier();
    }

    // (St) store
    #pragma unroll
    for (int k = 0; k < BLOCK / 64; k++) {
        block_store<float, 64>(drow + boff + 64 * k,
                               v.template select<64, 1>(64 * k).read(),
                               properties{alignment<16>});
    }
}

template <bool INV, bool PERM>
void launch_hadamard(sycl::queue& queue, const float* src, float* dst, const float* signs,
                     int n_rows, int width, int nblocks,
                     int perm_hd, int perm_nk, int perm_rep)
{
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)n_rows * (size_t)nblocks),
                              sycl::range<1>((size_t)nblocks)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                size_t row = it.get_group(0);
                int b      = (int)it.get_local_id(0);
                hadamard_row_block<HAD_BLOCK, INV, PERM>(
                    src, dst, signs, width, row, b, perm_hd, perm_nk, perm_rep);
            });
    });
}

// Shared validate + dispatch for the in-place and out-of-place entries.
int hadamard_rotate_impl(const float* src, float* dst, const float* signs, int n_rows, int width,
                         int block, int inverse, int perm_hd, int perm_nk, int perm_rep)
{
    if (src == nullptr || dst == nullptr || signs == nullptr || n_rows < 0 || width <= 0 ||
        (width % 1024) != 0 || (width / 1024) > 32 || block != 1024 ||
        ((((uintptr_t)src) | ((uintptr_t)dst) | ((uintptr_t)signs)) & 15) != 0) {
        return -4;
    }
    if (perm_rep > 1) {
        if (inverse != 0 || perm_hd <= 0 || perm_nk <= 0 || (perm_hd % 16) != 0 ||
            (long long)perm_hd * (long long)perm_nk * (long long)perm_rep != (long long)width) {
            return -4;
        }
    }
    if (n_rows == 0) return 0;
    if (src != dst) {
        // Partial overlap would race (a store may land on a block another thread
        // has not loaded yet); only exact aliasing (in place) or disjoint is allowed.
        const uintptr_t bytes = (uintptr_t)n_rows * (uintptr_t)width * sizeof(float);
        const uintptr_t s0 = (uintptr_t)src, d0 = (uintptr_t)dst;
        if (s0 < d0 + bytes && d0 < s0 + bytes) return -4;
    }

    auto& queue = get_queue();
    const int nblocks = width / 1024;
    if (perm_rep > 1) {
        launch_hadamard<false, true>(queue, src, dst, signs, n_rows, width, nblocks,
                                     perm_hd, perm_nk, perm_rep);
    } else if (inverse != 0) {
        launch_hadamard<true, false>(queue, src, dst, signs, n_rows, width, nblocks,
                                     perm_hd, perm_nk, perm_rep);
    } else {
        launch_hadamard<false, false>(queue, src, dst, signs, n_rows, width, nblocks,
                                      perm_hd, perm_nk, perm_rep);
    }
    return 0;
}

// Fused SwiGLU + forward signed FWHT (non-permuted) for one (row, block):
// v = (g / (1 + exp(-g))) * u * signs; FWHT; * (1/32). The SwiGLU expression is
// laiath_esimd_swiglu's vector path verbatim (esimd_elementwise.cpp) and the
// rotate stages are hadamard_row_block<1024,false,false>'s, so the output is
// bit-identical to swiglu -> hadamard_rotate_oop while `act` is never written.
// (kernel_optimizer run laiath_swiglu_hadamard_fuse_s1perf_prefill_r8 node 1.)
inline void swiglu_had_row_block(const float* gate, const float* up, float* dst,
                                 const float* signs, int width, size_t row, int b)
{
    const size_t off = row * (size_t)width + (size_t)HAD_BLOCK * b;
    const float* grow = gate + off;
    const float* urow = up + off;
    float* drow       = dst + off;
    const float* srow = signs + (size_t)HAD_BLOCK * b;
    simd<float, HAD_BLOCK> v;

    // rolled: see the (L) note in hadamard_row_block (unrolled it spilled 5248 B)
    #pragma nounroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        simd<float, 64> g = block_load<float, 64>(grow + 64 * k, properties{alignment<16>});
        simd<float, 64> u = block_load<float, 64>(urow + 64 * k, properties{alignment<16>});
        simd<float, 64> silu_g = g / (1.0f + exp(-g));
        simd<float, 64> a = silu_g * u;
        simd<float, 64> s = block_load<float, 64>(srow + 64 * k, properties{alignment<16>});
        v.template select<64, 1>(64 * k) = a * s;
    }

    had_fwht_1024(v);
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        v.template select<64, 1>(64 * k) *= (1.0f / 32.0f);
    }

    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        block_store<float, 64>(drow + 64 * k, v.template select<64, 1>(64 * k).read(),
                               properties{alignment<16>});
    }
}

// ---------------------------------------------------------------------------
// 12-10 S1 item C: bf16 X-stage fold. The prefill PTQ1_0 GEMM (LGRF DLL) first
// converts its f32 input to bf16 (stage_x_bf16: `simd<bf16,N> b = v`, row-major
// [M][K]) into the pgq staging arena. The producer kernels below already hold the
// rotated row block in registers, so they also write that bf16 copy; the GEMM then
// reuses it through its X-stage record (laiath_esimd_gemm_ptq1_0_seed_x).
// The conversion is the same `simd<bf16,64> b = v` (hardware RNE) as stage_x_bf16.
// ---------------------------------------------------------------------------
using stage_bf16 = sycl::ext::oneapi::bfloat16;

// Store the bf16 copy of one 1024-float register block (row-major, like stage_x_bf16).
inline void stage_store_block(uint16_t* srow, simd<float, HAD_BLOCK>& v)
{
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        simd<float, 64> f = v.template select<64, 1>(64 * k);
        simd<stage_bf16, 64> b = f;
        simd<uint16_t, 64> bu = b.template bit_cast_view<uint16_t>();
        block_store<uint16_t, 64>(srow + 64 * k, bu, properties{alignment<16>});
    }
}

// swiglu_had_row_block + bf16 stage of the rotated output. Separate function (the
// shared swiglu_had_row_block above is untouched); the f32 arithmetic is verbatim.
inline void swiglu_had_stage_row_block(const float* gate, const float* up, float* dst,
                                       uint16_t* stage, const float* signs, int width,
                                       size_t row, int b)
{
    const size_t off = row * (size_t)width + (size_t)HAD_BLOCK * b;
    const float* grow = gate + off;
    const float* urow = up + off;
    float* drow       = dst + off;
    const float* srow = signs + (size_t)HAD_BLOCK * b;
    simd<float, HAD_BLOCK> v;

    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        simd<float, 64> g = block_load<float, 64>(grow + 64 * k, properties{alignment<16>});
        simd<float, 64> u = block_load<float, 64>(urow + 64 * k, properties{alignment<16>});
        simd<float, 64> silu_g = g / (1.0f + exp(-g));
        simd<float, 64> a = silu_g * u;
        simd<float, 64> s = block_load<float, 64>(srow + 64 * k, properties{alignment<16>});
        v.template select<64, 1>(64 * k) = a * s;
    }

    had_fwht_1024(v);
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        v.template select<64, 1>(64 * k) *= (1.0f / 32.0f);
    }

    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        block_store<float, 64>(drow + 64 * k, v.template select<64, 1>(64 * k).read(),
                               properties{alignment<16>});
    }
    stage_store_block(stage + off, v);
}

// Forward non-permuted rotate of one (row, block) + bf16 stage: the stages of
// hadamard_row_block<1024,false,false> verbatim (load, * signs, FWHT, * 1/32, store).
inline void rot_stage_row_block(const float* src, float* dst, uint16_t* stage,
                                const float* signs, int width, size_t row, int b)
{
    const int boff = HAD_BLOCK * b;
    const size_t roff = row * (size_t)width + (size_t)boff;
    simd<float, HAD_BLOCK> v;
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        v.template select<64, 1>(64 * k) =
            block_load<float, 64>(src + roff + 64 * k, properties{alignment<16>});
    }
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        simd<float, 64> s =
            block_load<float, 64>(signs + boff + 64 * k, properties{alignment<16>});
        v.template select<64, 1>(64 * k) *= s;
    }
    had_fwht_1024(v);
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        v.template select<64, 1>(64 * k) *= (1.0f / 32.0f);
    }
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        block_store<float, 64>(dst + roff + 64 * k, v.template select<64, 1>(64 * k).read(),
                               properties{alignment<16>});
    }
    stage_store_block(stage + roff, v);
}

int swiglu_hadamard_rotate_stage_impl(const float* gate, const float* up, float* dst,
                                      uint16_t* stage, const float* signs, int n_rows,
                                      int width, int block)
{
    if (gate == nullptr || up == nullptr || dst == nullptr || stage == nullptr ||
        signs == nullptr || n_rows < 0 || width <= 0 || (width % 1024) != 0 ||
        (width / 1024) > 32 || block != 1024 ||
        ((((uintptr_t)gate) | ((uintptr_t)up) | ((uintptr_t)dst) | ((uintptr_t)signs) |
          ((uintptr_t)stage)) & 15) != 0) {
        return -4;
    }
    if (n_rows == 0) return 0;
    // dst and stage are written: each disjoint from gate, up, signs and each other.
    const uintptr_t bytes = (uintptr_t)n_rows * (uintptr_t)width * sizeof(float);
    const uintptr_t sbytes = (uintptr_t)n_rows * (uintptr_t)width * sizeof(uint16_t);
    const uintptr_t wbytes = (uintptr_t)width * sizeof(float);
    auto ov = [](uintptr_t a, uintptr_t an, uintptr_t b, uintptr_t bn) {
        return a < b + bn && b < a + an;
    };
    const uintptr_t d0 = (uintptr_t)dst, g0 = (uintptr_t)gate, u0 = (uintptr_t)up;
    const uintptr_t s0 = (uintptr_t)stage, z0 = (uintptr_t)signs;
    if (ov(g0, bytes, d0, bytes) || ov(u0, bytes, d0, bytes) || ov(z0, wbytes, d0, bytes) ||
        ov(g0, bytes, s0, sbytes) || ov(u0, bytes, s0, sbytes) || ov(z0, wbytes, s0, sbytes) ||
        ov(d0, bytes, s0, sbytes)) {
        return -4;
    }

    auto& queue = get_queue();
    const int nblocks = width / 1024;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)n_rows * (size_t)nblocks),
                              sycl::range<1>((size_t)nblocks)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                swiglu_had_stage_row_block(gate, up, dst, stage, signs, width, it.get_group(0),
                                           (int)it.get_local_id(0));
            });
    });
    return 0;
}

int swiglu_hadamard_rotate_impl(const float* gate, const float* up, float* dst,
                                const float* signs, int n_rows, int width, int block)
{
    if (gate == nullptr || up == nullptr || dst == nullptr || signs == nullptr || n_rows < 0 ||
        width <= 0 || (width % 1024) != 0 || (width / 1024) > 32 || block != 1024 ||
        ((((uintptr_t)gate) | ((uintptr_t)up) | ((uintptr_t)dst) | ((uintptr_t)signs)) & 15) != 0) {
        return -4;
    }
    if (n_rows == 0) return 0;
    // dst must not overlap gate or up (other threads still read them while a
    // block is stored); gate/up may alias each other (read-only).
    const uintptr_t bytes = (uintptr_t)n_rows * (uintptr_t)width * sizeof(float);
    const uintptr_t d0 = (uintptr_t)dst, g0 = (uintptr_t)gate, u0 = (uintptr_t)up;
    if ((g0 < d0 + bytes && d0 < g0 + bytes) || (u0 < d0 + bytes && d0 < u0 + bytes)) return -4;

    auto& queue = get_queue();
    const int nblocks = width / 1024;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)n_rows * (size_t)nblocks),
                              sycl::range<1>((size_t)nblocks)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                swiglu_had_row_block(gate, up, dst, signs, width, it.get_group(0),
                                     (int)it.get_local_id(0));
            });
    });
    return 0;
}

// ---------------------------------------------------------------------------
// Fused prefill residual add + RMSNorm + bf16 cast + forward K3 rotate
// (task 12-10 S1 perf, item B). Prefill-only (m > 64); the shared add /
// rms_norm / f32_to_bf16_copy / hadamard kernels are untouched.
//
// Bit-identity contract vs the 4-kernel chain
//   laiath_esimd_add(hidden, delta -> hidden)            (skipped when delta == null)
//   laiath_esimd_rms_norm(hidden, w -> normed)
//   laiath_esimd_f32_to_bf16_copy(normed -> normed_bf16)  (skipped when bf16 == null)
//   laiath_esimd_hadamard_rotate_oop(normed -> rot, rot_rows rows)
// with the crate-wide -fno-associative-math -ffp-contract=off flags:
//   * add: s = h + d per element (same single rounding).
//   * sum of squares: per 64-chunk detail::sum<float,float,64>(c*c) (the
//     rms_norm expression verbatim), then the chunk partials are added serially
//     from 0.0f in chunk order 0..width/64-1 — rms_norm's own order. Each thread
//     owns 16 consecutive chunks; partials go through SLM, every thread re-sums
//     all of them in the same order (no second barrier, no broadcast).
//   * rms_inv = 1.0f / sqrt(sum / (float)width + eps); normed = (s * rms_inv) * w.
//   * bf16: integer RNE of bf16_store (esimd_elementwise_int4.cpp).
//   * rotate: hadamard_row_block<1024,false,false>'s stages on the normed value.
// Rows [nrows, rot_rows) are rotate-only (load `normed`, as the chain's
// bucketed rotate does for the rows rms_norm did not write).
//
// Work: one work-group per row, nblocks = width/1024 threads, one 1024-block
// per thread held in registers (64 GRF) across the single barrier.
// Race surface: the barrier orders every thread's partial store before any
// read; each thread loads/stores only its own block of hidden / normed / rot;
// rot, normed, normed_bf16 must be disjoint from each other and from hidden /
// delta (checked at the entry).
// ---------------------------------------------------------------------------
constexpr int FNR_MAX_BLOCKS = 32;
constexpr int FNR_CHUNKS = HAD_BLOCK / 64; // 16 chunks of 64 per thread

// STAGE (item C): also store the bf16 copy of `rot` into `stage` (row-major).
template <bool STAGE>
inline void fused_norm_rot_row_block(float* hidden, const float* delta, const float* weight,
                                     float* normed, uint16_t* normed_bf16, float* rot,
                                     uint16_t* stage, const float* signs, int width,
                                     int nblocks, float eps, size_t row, int b)
{
    const int boff = HAD_BLOCK * b;
    const size_t roff = row * (size_t)width + (size_t)boff;
    float* hrow = hidden + roff;
    simd<float, HAD_BLOCK> v;

    // (A) residual add (or plain load) — store hidden back, as laiath_esimd_add does.
    #pragma unroll
    for (int k = 0; k < FNR_CHUNKS; k++) {
        simd<float, 64> h = block_load<float, 64>(hrow + 64 * k, properties{alignment<16>});
        if (delta != nullptr) {
            simd<float, 64> d = block_load<float, 64>(delta + roff + 64 * k, properties{alignment<16>});
            h = h + d;
            block_store<float, 64>(hrow + 64 * k, h, properties{alignment<16>});
        }
        v.template select<64, 1>(64 * k) = h;
    }

    // (R) per-chunk sum of squares -> SLM, barrier, serial re-sum in chunk order.
    simd<float, FNR_CHUNKS> part;
    #pragma unroll
    for (int k = 0; k < FNR_CHUNKS; k++) {
        simd<float, 64> c = v.template select<64, 1>(64 * k);
        part[k] = sycl::ext::intel::esimd::detail::sum<float, float, 64>(c * c);
    }
    slm_block_store<float, FNR_CHUNKS>((uint32_t)(b * FNR_CHUNKS * sizeof(float)), part);
    barrier();
    float sq_sum = 0.0f;
    for (int j = 0; j < nblocks; j++) {
        simd<float, FNR_CHUNKS> q =
            slm_block_load<float, FNR_CHUNKS>((uint32_t)(j * FNR_CHUNKS * sizeof(float)));
        #pragma unroll
        for (int i = 0; i < FNR_CHUNKS; i++) sq_sum += q[i];
    }
    const float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)width + eps);

    // (N) normalize + weight; store f32 (+ bf16 RNE); (S) * signs.
    float* nrow = normed + roff;
    #pragma unroll
    for (int k = 0; k < FNR_CHUNKS; k++) {
        simd<float, 64> w = block_load<float, 64>(weight + boff + 64 * k, properties{alignment<16>});
        simd<float, 64> x = v.template select<64, 1>(64 * k);
        simd<float, 64> nv = x * rms_inv * w;
        block_store<float, 64>(nrow + 64 * k, nv, properties{alignment<16>});
        if (normed_bf16 != nullptr) {
            simd<uint32_t, 64> bits = nv.template bit_cast_view<uint32_t>();
            simd<uint32_t, 64> rnd = ((bits >> 16) & 1) + 0x7FFF;
            bits = bits + rnd;
            simd<uint16_t, 64> o = (bits >> 16);
            block_store<uint16_t, 64>(normed_bf16 + roff + 64 * k, o, properties{alignment<16>});
        }
        simd<float, 64> s = block_load<float, 64>(signs + boff + 64 * k, properties{alignment<16>});
        v.template select<64, 1>(64 * k) = nv * s;
    }

    // (W) FWHT, (N) normalize once, (St) store rot.
    had_fwht_1024(v);
    #pragma unroll
    for (int k = 0; k < FNR_CHUNKS; k++) {
        v.template select<64, 1>(64 * k) *= (1.0f / 32.0f);
    }
    float* rrow = rot + roff;
    #pragma unroll
    for (int k = 0; k < FNR_CHUNKS; k++) {
        block_store<float, 64>(rrow + 64 * k, v.template select<64, 1>(64 * k).read(),
                               properties{alignment<16>});
    }
    if constexpr (STAGE) {
        stage_store_block(stage + roff, v);
    }
}

inline bool fnr_overlap(const void* a, size_t abytes, const void* b, size_t bbytes)
{
    if (a == nullptr || b == nullptr || abytes == 0 || bbytes == 0) return false;
    const uintptr_t a0 = (uintptr_t)a, b0 = (uintptr_t)b;
    return a0 < b0 + bbytes && b0 < a0 + abytes;
}

// `stage` == null: the item B kernel; non-null (item C): also writes the bf16 copy of
// rot rows [0, rot_rows) into `stage` (row-major [rot_rows][width] u16).
int fused_norm_rot_impl(float* hidden, const float* delta, const float* weight, float* normed,
                        uint16_t* normed_bf16, float* rot, uint16_t* stage, const float* signs,
                        int nrows, int rot_rows, int width, float eps)
{
    if (hidden == nullptr || weight == nullptr || normed == nullptr || rot == nullptr ||
        signs == nullptr || nrows < 0 || rot_rows < nrows || width <= 0 ||
        (width % HAD_BLOCK) != 0 || (width / HAD_BLOCK) > FNR_MAX_BLOCKS ||
        ((((uintptr_t)hidden) | ((uintptr_t)delta) | ((uintptr_t)weight) | ((uintptr_t)normed) |
          ((uintptr_t)normed_bf16) | ((uintptr_t)rot) | ((uintptr_t)signs) |
          ((uintptr_t)stage)) & 15) != 0) {
        return -4;
    }
    if (rot_rows == 0) return 0;
    const size_t w = (size_t)width;
    const size_t hb = (size_t)nrows * w * sizeof(float);
    const size_t nb = (size_t)rot_rows * w * sizeof(float);
    const size_t bb = (size_t)nrows * w * sizeof(uint16_t);
    const size_t sb = (size_t)rot_rows * w * sizeof(uint16_t);
    const size_t wb = w * sizeof(float);
    // Every written range is disjoint from every other accessed range.
    if (fnr_overlap(rot, nb, hidden, hb) || fnr_overlap(rot, nb, delta, hb) ||
        fnr_overlap(rot, nb, normed, nb) || fnr_overlap(rot, nb, normed_bf16, bb) ||
        fnr_overlap(normed, nb, hidden, hb) || fnr_overlap(normed, nb, delta, hb) ||
        fnr_overlap(normed, nb, normed_bf16, bb) || fnr_overlap(normed_bf16, bb, hidden, hb) ||
        fnr_overlap(normed_bf16, bb, delta, hb) || fnr_overlap(hidden, hb, delta, hb) ||
        fnr_overlap(rot, nb, weight, wb) || fnr_overlap(rot, nb, signs, wb) ||
        fnr_overlap(stage, sb, hidden, hb) || fnr_overlap(stage, sb, delta, hb) ||
        fnr_overlap(stage, sb, normed, nb) || fnr_overlap(stage, sb, normed_bf16, bb) ||
        fnr_overlap(stage, sb, rot, nb) || fnr_overlap(stage, sb, weight, wb) ||
        fnr_overlap(stage, sb, signs, wb)) {
        return -4;
    }

    auto& queue = get_queue();
    const int nblocks = width / HAD_BLOCK;
    if (stage == nullptr) {
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)rot_rows * (size_t)nblocks),
                                  sycl::range<1>((size_t)nblocks)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    slm_init<FNR_MAX_BLOCKS * FNR_CHUNKS * sizeof(float)>();
                    const size_t row = it.get_group(0);
                    const int b = (int)it.get_local_id(0);
                    if (row < (size_t)nrows) {
                        // Uniform per work-group: every thread of the row reaches the barrier.
                        fused_norm_rot_row_block<false>(hidden, delta, weight, normed, normed_bf16,
                                                        rot, nullptr, signs, width, nblocks, eps,
                                                        row, b);
                    } else {
                        hadamard_row_block<HAD_BLOCK, false, false>(normed, rot, signs, width,
                                                                    row, b, 0, 0, 0);
                    }
                });
        });
    } else {
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)rot_rows * (size_t)nblocks),
                                  sycl::range<1>((size_t)nblocks)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    slm_init<FNR_MAX_BLOCKS * FNR_CHUNKS * sizeof(float)>();
                    const size_t row = it.get_group(0);
                    const int b = (int)it.get_local_id(0);
                    if (row < (size_t)nrows) {
                        fused_norm_rot_row_block<true>(hidden, delta, weight, normed, normed_bf16,
                                                       rot, stage, signs, width, nblocks, eps,
                                                       row, b);
                    } else {
                        // Bucket tail rows: rotate-only from `normed` (as the chain does) + stage.
                        rot_stage_row_block(normed, rot, stage, signs, width, row, b);
                    }
                });
        });
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 12-10 S1 item D2: FA output fold. One (row, block) of
//   rot = rotate(sigmoid(gate) * f32(o_bf16))   [+ bf16 stage of rot]
// The chain it replaces (attention_qwen.rs fa_forward_qwen, bf16 HD256 SDP arm):
//   laiath_bf16_to_f32_copy(o_bf16 -> fa_out)            exact (bf16 bits << 16)
//   laiath_esimd_sigmoid(gate -> gate)    vector path:   1.0f / (1.0f + exp(-v))
//   laiath_esimd_mul(gate, fa_out -> fa_out) vector path: va * vb  (va = sigmoid)
//   laiath_esimd_hadamard_rotate_oop(fa_out -> rot)      hadamard_row_block<1024,false,false>
// Every expression is the shared kernels' vector path verbatim (width % 64 == 0, so
// the scalar tails never run); fa_out / gate are not written.
// ---------------------------------------------------------------------------
template <bool STAGE>
inline void fa_gate_had_row_block(const uint16_t* o, const float* gate, float* dst,
                                  uint16_t* stage, const float* signs, int width, size_t row,
                                  int b)
{
    const size_t off = row * (size_t)width + (size_t)HAD_BLOCK * b;
    const float* srow = signs + (size_t)HAD_BLOCK * b;
    simd<float, HAD_BLOCK> v;
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        simd<uint16_t, 64> ob = block_load<uint16_t, 64>(o + off + 64 * k, properties{alignment<16>});
        simd<uint32_t, 64> ou = ob;
        ou = ou << 16;
        simd<float, 64> a = ou.template bit_cast_view<float>();
        simd<float, 64> g = block_load<float, 64>(gate + off + 64 * k, properties{alignment<16>});
        simd<float, 64> sg = 1.0f / (1.0f + exp(-g));
        simd<float, 64> m = sg * a;
        simd<float, 64> s = block_load<float, 64>(srow + 64 * k, properties{alignment<16>});
        v.template select<64, 1>(64 * k) = m * s;
    }
    had_fwht_1024(v);
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        v.template select<64, 1>(64 * k) *= (1.0f / 32.0f);
    }
    #pragma unroll
    for (int k = 0; k < HAD_BLOCK / 64; k++) {
        block_store<float, 64>(dst + off + 64 * k, v.template select<64, 1>(64 * k).read(),
                               properties{alignment<16>});
    }
    if constexpr (STAGE) {
        stage_store_block(stage + off, v);
    }
}

int fa_gate_had_impl(const uint16_t* o, const float* gate, float* rot, uint16_t* stage,
                     const float* signs, int n_rows, int width)
{
    if (o == nullptr || gate == nullptr || rot == nullptr || signs == nullptr || n_rows < 0 ||
        width <= 0 || (width % HAD_BLOCK) != 0 || (width / HAD_BLOCK) > 32 ||
        ((((uintptr_t)o) | ((uintptr_t)gate) | ((uintptr_t)rot) | ((uintptr_t)signs) |
          ((uintptr_t)stage)) & 15) != 0) {
        return -4;
    }
    if (n_rows == 0) return 0;
    const size_t n = (size_t)n_rows * (size_t)width;
    const size_t fb = n * sizeof(float), hb = n * sizeof(uint16_t);
    const size_t sgb = (size_t)width * sizeof(float);
    if (fnr_overlap(rot, fb, o, hb) || fnr_overlap(rot, fb, gate, fb) ||
        fnr_overlap(rot, fb, signs, sgb) || fnr_overlap(stage, hb, rot, fb) ||
        fnr_overlap(stage, hb, o, hb) || fnr_overlap(stage, hb, gate, fb) ||
        fnr_overlap(stage, hb, signs, sgb)) {
        return -4;
    }
    auto& queue = get_queue();
    const int nblocks = width / HAD_BLOCK;
    const sycl::nd_range<1> nd(sycl::range<1>((size_t)n_rows * (size_t)nblocks),
                               sycl::range<1>((size_t)nblocks));
    if (stage == nullptr) {
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(nd, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                fa_gate_had_row_block<false>(o, gate, rot, nullptr, signs, width,
                                             it.get_group(0), (int)it.get_local_id(0));
            });
        });
    } else {
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(nd, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                fa_gate_had_row_block<true>(o, gate, rot, stage, signs, width,
                                            it.get_group(0), (int)it.get_local_id(0));
            });
        });
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 12-10 S1 item D1: GDN output fold.
//   rot = rotate_perm(rms_norm_swiglu(x, weight, gate))   [+ bf16 stage of rot]
// The chain it replaces (gdn.rs gdn_forward F32 prefill):
//   laiath_rms_norm_swiglu_f32_gdn(norm_buf, ssm_norm, gate -> gdn_out)   (SYCL, sycl::exp /
//     sycl::rsqrt), per head row of GDN_HD = 128 columns: one sub-group of 16 lanes, lane l
//     sums x[l + 16 j]^2 for j = 0..7 (ss += v * v), xor-butterfly 8/4/2/1,
//     sc = rsqrt(ss / 128 + eps), dst = (g / (1 + exp(-g))) * (v * sc * w)
//   laiath_esimd_hadamard_rotate_oop(gdn_out -> rot, perm = (128, nk, rep)):
//     gather, * signs, FWHT strides 1..512 ascending, * (1/32)
// This is a plain SYCL (non-ESIMD) sub-group kernel on purpose: the norm/swiglu part must
// use sycl::exp / sycl::rsqrt exactly as the SYCL reference does (an ESIMD exp/rsqrt port
// differed by up to 2.9e-6 in ~4% of heads). One sub-group = one (row, 1024 block); lane l
// holds the 64 elements e = 128 h + 16 j + l (head h = 0..7 of the block, j = 0..7), i.e.
// exactly the reference's per-lane columns of each head, so the norm runs verbatim. The
// FWHT strides 1/2/4/8 are lane bits (xor shuffles: lower lane keeps a + b, upper b' = a - b),
// strides 16..512 are register-index strides 1..32. Every butterfly is a single fadd/fsub
// with the K3 operand pairing and stage order, so the rot bits equal the chain's.
// No SLM, no barrier, gdn_out is never written.
// ---------------------------------------------------------------------------
constexpr int GDN_HD = 128;

template <bool STAGE>
void launch_gdn_norm_had(sycl::queue& queue, const float* x, const float* weight,
                         const float* gate, float* rot, uint16_t* stage, const float* signs,
                         int n_rows, int width, int nblocks, int perm_nk, int perm_rep, float eps)
{
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)n_rows * (size_t)nblocks * 16),
                              sycl::range<1>((size_t)nblocks * 16)),
            [=](sycl::nd_item<1> it) [[intel::reqd_sub_group_size(16)]] {
                const auto sg = it.get_sub_group();
                const int l = (int)sg.get_local_id()[0];
                const size_t row = it.get_group(0);
                const int b = (int)(it.get_local_id(0) / 16);
                const int boff = HAD_BLOCK * b;
                const size_t rbase = row * (size_t)width;
                float w[8];
                #pragma unroll
                for (int j = 0; j < 8; j++) w[j] = weight[l + 16 * j];
                float v[64];
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) {
                    const int c  = boff / GDN_HD + hh;
                    const int kk = c / perm_rep;
                    const int rr = c % perm_rep;
                    const size_t i0 = rbase + (size_t)(kk + perm_nk * rr) * GDN_HD;
                    float xv[8];
                    float ss = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        xv[j] = x[i0 + l + 16 * j];
                        ss += xv[j] * xv[j];
                    }
                    #pragma unroll
                    for (int offset = 8; offset > 0; offset >>= 1) {
                        ss += sycl::permute_group_by_xor(sg, ss, offset);
                    }
                    const float sc = sycl::rsqrt(ss / (float)GDN_HD + eps);
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float normed = xv[j] * sc * w[j];
                        const float g = gate[i0 + l + 16 * j];
                        const float silu_g = g / (1.0f + sycl::exp(-g));
                        const float t = silu_g * normed;
                        v[8 * hh + j] = t * signs[boff + GDN_HD * hh + 16 * j + l];
                    }
                }
                // FWHT strides 1, 2, 4, 8: across lanes.
                #pragma unroll
                for (int hs = 1; hs <= 8; hs <<= 1) {
                    const bool upper = (l & hs) != 0;
                    #pragma unroll
                    for (int i = 0; i < 64; i++) {
                        const float o = sycl::permute_group_by_xor(sg, v[i], hs);
                        v[i] = upper ? (o - v[i]) : (v[i] + o);
                    }
                }
                // FWHT strides 16 .. 512: register index strides 1 .. 32.
                #pragma unroll
                for (int s = 1; s <= 32; s <<= 1) {
                    #pragma unroll
                    for (int i = 0; i < 64; i++) {
                        if ((i & s) == 0) {
                            const float a = v[i];
                            const float bb = v[i + s];
                            v[i]     = a + bb;
                            v[i + s] = a - bb;
                        }
                    }
                }
                float* drow = rot + rbase + boff;
                #pragma unroll
                for (int i = 0; i < 64; i++) {
                    const float r = v[i] * (1.0f / 32.0f);
                    const int e = GDN_HD * (i / 8) + 16 * (i % 8) + l;
                    drow[e] = r;
                    if constexpr (STAGE) {
                        stage[rbase + boff + e] = sycl::bit_cast<uint16_t>(stage_bf16(r));
                    }
                }
            });
    });
}

int gdn_norm_had_impl(const float* x, const float* weight, const float* gate, float* rot,
                      uint16_t* stage, const float* signs, int n_rows, int width, int perm_hd,
                      int perm_nk, int perm_rep, float eps)
{
    if (x == nullptr || weight == nullptr || gate == nullptr || rot == nullptr ||
        signs == nullptr || n_rows < 0 || width <= 0 || (width % HAD_BLOCK) != 0 ||
        (width / HAD_BLOCK) > 32 || perm_hd != GDN_HD || perm_nk <= 0 || perm_rep <= 0 ||
        (long long)perm_hd * (long long)perm_nk * (long long)perm_rep != (long long)width ||
        ((((uintptr_t)x) | ((uintptr_t)weight) | ((uintptr_t)gate) | ((uintptr_t)rot) |
          ((uintptr_t)signs) | ((uintptr_t)stage)) & 15) != 0) {
        return -4;
    }
    if (n_rows == 0) return 0;
    const size_t n = (size_t)n_rows * (size_t)width;
    const size_t fb = n * sizeof(float), hb = n * sizeof(uint16_t);
    const size_t sgb = (size_t)width * sizeof(float), wb = (size_t)GDN_HD * sizeof(float);
    if (fnr_overlap(rot, fb, x, fb) || fnr_overlap(rot, fb, gate, fb) ||
        fnr_overlap(rot, fb, weight, wb) || fnr_overlap(rot, fb, signs, sgb) ||
        fnr_overlap(stage, hb, rot, fb) || fnr_overlap(stage, hb, x, fb) ||
        fnr_overlap(stage, hb, gate, fb) || fnr_overlap(stage, hb, weight, wb) ||
        fnr_overlap(stage, hb, signs, sgb)) {
        return -4;
    }
    auto& queue = get_queue();
    const int nblocks = width / HAD_BLOCK;
    if (stage == nullptr) {
        launch_gdn_norm_had<false>(queue, x, weight, gate, rot, nullptr, signs, n_rows, width,
                                   nblocks, perm_nk, perm_rep, eps);
    } else {
        launch_gdn_norm_had<true>(queue, x, weight, gate, rot, stage, signs, n_rows, width,
                                  nblocks, perm_nk, perm_rep, eps);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// t265 (task 12-12-bonsai27b-batch-decode, glue Stage 2): bf16 decode residual
// add + RMSNorm + f32 mirror + forward K3 rotate in ONE launch.
//
// Bit-identity contract vs the 2-kernel chain (crate-wide -fno-associative-math
// -ffp-contract=off, same in esimd_fused.cpp and this TU):
//   F32ADD = false: laiath_fused_add_rms_norm_bf16_f32out(hidden, attn_out, w -> normed, normed_f32)
//   F32ADD = true : laiath_fused_add_rms_norm_f32add_bf16_f32out(hidden, add_f32, w -> normed,
//                   normed_f32, add_bf16)
//   then          laiath_esimd_hadamard_rotate_oop(normed_f32 -> rot, nrows, width, fwd, no perm)
//   * Passes 1/2 are fused_add_rms_norm_bf16_impl's multi-thread path verbatim
//     (esimd_fused.cpp): FARN_T = 8 threads per row, 64-element chunks split in
//     contiguous runs per thread, per-chunk detail::sum<float,float,64>(r*r)
//     accumulated serially per thread, SLM partials, thread 0
//     reduce<float>(parts, plus) -> rms_inv = 1/sqrt(total/ncols + eps),
//     v = vh * rms_inv * w, integer RNE to bf16, widened (bits << 16) f32 mirror.
//   * Pass 2 also stores the widened mirror into SLM; after one barrier thread
//     b < width/1024 runs hadamard_row_block<1024,false,false>'s stages on block
//     b loaded from SLM (the same bits the chain's rotate loads from normed_f32):
//     * signs, had_fwht_1024, * (1/32), store rot.
// Shape: width % 1024 == 0 and width / 1024 <= FARN_T (else -5: caller keeps the
// chain). Race: barriers order pass-1 partial stores before thread 0's reduce,
// the rms_inv slot before pass 2, and every pass-2 SLM store before any
// rotate-phase SLM load; global writes are per-thread disjoint ranges; rot must
// be disjoint from every other range (checked, -4).
// ---------------------------------------------------------------------------
constexpr int FRR_T = 8;                                   // = esimd_fused.cpp FARN_T
constexpr int FRR_EPT = 64;                                // = esimd_fused.cpp EPT
constexpr int FRR_MAX_W = FRR_T * HAD_BLOCK;               // 8192
constexpr uint32_t FRR_PART_OFF = FRR_MAX_W * sizeof(float);
constexpr uint32_t FRR_SLM_BYTES = FRR_PART_OFF + (FRR_T + 1) * sizeof(float);

template <bool F32ADD>
int fused_add_norm_rot_impl(uint16_t* hidden, const uint16_t* attn_out, const float* add_f32,
                            uint16_t* add_bf16, const float* weight, uint16_t* normed,
                            float* normed_f32, float* rot, const float* signs,
                            int nrows, int ncols, float eps)
{
    if (hidden == nullptr || weight == nullptr || normed == nullptr || normed_f32 == nullptr ||
        rot == nullptr || signs == nullptr || nrows < 0 || ncols <= 0 ||
        (F32ADD ? (add_f32 == nullptr || add_bf16 == nullptr) : (attn_out == nullptr)) ||
        ((((uintptr_t)rot) | ((uintptr_t)signs) | ((uintptr_t)normed_f32)) & 15) != 0) {
        return -4;
    }
    if ((ncols % HAD_BLOCK) != 0 || ncols > FRR_MAX_W) return -5;
    if (nrows == 0) return 0;
    const size_t w = (size_t)ncols;
    const size_t fb = (size_t)nrows * w * sizeof(float);
    const size_t hb = (size_t)nrows * w * sizeof(uint16_t);
    const size_t wb = w * sizeof(float);
    // rot (written, fb bytes) must be disjoint from every other operand range: one table, one check.
    struct FnrRange { const void* p; size_t n; };
    FnrRange others[] = {{hidden, hb}, {normed, hb}, {normed_f32, fb}, {weight, wb}, {signs, wb},
                         {nullptr, 0}, {nullptr, 0}};
    if constexpr (F32ADD) {
        others[5] = {add_bf16, hb};
        others[6] = {add_f32, fb};
    } else {
        others[5] = {attn_out, hb};
    }
    for (const FnrRange& o : others)
        if (fnr_overlap(rot, fb, o.p, o.n)) return -4;

    auto& queue = get_queue();
    const int chunks_per_row = ncols / FRR_EPT;
    const int nblocks = ncols / HAD_BLOCK;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>((size_t)nrows * FRR_T, FRR_T),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int T = FRR_T;
                constexpr int EPT = FRR_EPT;
                slm_init<FRR_SLM_BYTES>();
                const int row = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                uint16_t* row_hidden = hidden + row * ncols;
                uint16_t* row_normed = normed + row * ncols;
                const int chunks_per_thread = chunks_per_row / T;
                const int chunk_start = tid * chunks_per_thread;
                const int chunk_end = chunk_start + chunks_per_thread;

                // --- Pass 1: residual add + accumulate sq_sum (esimd_fused.cpp verbatim) ---
                float partial_sq = 0.0f;
                #pragma unroll 1
                for (int ci = chunk_start; ci < chunk_end; ci++) {
                    int c = ci * EPT;
                    simd<uint16_t, EPT> hraw = block_load<uint16_t, EPT>(row_hidden + c);
                    simd<uint32_t, EPT> hbits = hraw;
                    hbits = hbits << 16;
                    simd<float, EPT> vh = hbits.template bit_cast_view<float>();
                    simd<float, EPT> va;
                    if constexpr (F32ADD) {
                        simd<float, EPT> af = block_load<float, EPT>(add_f32 + (size_t)row * ncols + c);
                        simd<uint32_t, EPT> ab = af.template bit_cast_view<uint32_t>();
                        simd<uint32_t, EPT> ar = ((ab >> 16) & 1) + 0x7FFF;
                        ab = ab + ar;
                        simd<uint16_t, EPT> a16 = (ab >> 16);
                        block_store<uint16_t, EPT>(add_bf16 + (size_t)row * ncols + c, a16);
                        simd<uint32_t, EPT> awide = a16;
                        awide = awide << 16;
                        va = awide.template bit_cast_view<float>();
                    } else {
                        simd<uint16_t, EPT> araw = block_load<uint16_t, EPT>(attn_out + row * ncols + c);
                        simd<uint32_t, EPT> abits = araw;
                        abits = abits << 16;
                        va = abits.template bit_cast_view<float>();
                    }
                    simd<float, EPT> sum = vh + va;
                    simd<uint32_t, EPT> bits = sum.template bit_cast_view<uint32_t>();
                    simd<uint32_t, EPT> rbias = ((bits >> 16) & 1) + 0x7FFF;
                    bits = (bits + rbias) & 0xFFFF0000u;
                    simd<float, EPT> rounded = bits.template bit_cast_view<float>();
                    simd<uint16_t, EPT> out = (bits >> 16);
                    block_store<uint16_t, EPT>(row_hidden + c, out);
                    partial_sq += detail::sum<float, float, EPT>(rounded * rounded);
                }
                {
                    simd<float, 1> pv = partial_sq;
                    slm_block_store<float, 1>(FRR_PART_OFF + (uint32_t)(tid * sizeof(float)), pv);
                }
                barrier();
                if (tid == 0) {
                    simd<float, T> parts = slm_block_load<float, T>(FRR_PART_OFF);
                    float total = reduce<float>(parts, std::plus<>());
                    float rms_inv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                    simd<float, 1> rv = rms_inv;
                    slm_block_store<float, 1>(FRR_PART_OFF + (uint32_t)(T * sizeof(float)), rv);
                }
                barrier();
                float rms_inv;
                {
                    simd<float, 1> rv = slm_block_load<float, 1>(FRR_PART_OFF + (uint32_t)(T * sizeof(float)));
                    rms_inv = rv[0];
                }

                // --- Pass 2: normalize + weight -> bf16, f32 mirror (global + SLM stage) ---
                #pragma unroll 1
                for (int ci = chunk_start; ci < chunk_end; ci++) {
                    int c = ci * EPT;
                    simd<uint16_t, EPT> hraw = block_load<uint16_t, EPT>(row_hidden + c);
                    simd<uint32_t, EPT> hbits = hraw;
                    hbits = hbits << 16;
                    simd<float, EPT> vh = hbits.template bit_cast_view<float>();
                    simd<float, EPT> wv = block_load<float, EPT>(weight + c);
                    simd<float, EPT> v = vh * rms_inv * wv;
                    simd<uint32_t, EPT> bits = v.template bit_cast_view<uint32_t>();
                    simd<uint32_t, EPT> rnd = ((bits >> 16) & 1) + 0x7FFF;
                    bits = bits + rnd;
                    simd<uint16_t, EPT> out = (bits >> 16);
                    block_store<uint16_t, EPT>(row_normed + c, out);
                    simd<uint32_t, EPT> wide = bits & 0xFFFF0000u;
                    simd<float, EPT> wf = wide.template bit_cast_view<float>();
                    block_store<float, EPT>(normed_f32 + (size_t)row * ncols + c, wf);
                    slm_block_store<float, EPT>((uint32_t)(c * sizeof(float)), wf);
                }
                barrier();

                // --- Rotate: hadamard_row_block<1024,false,false> stages on block tid ---
                if (tid < nblocks) {
                    const int boff = HAD_BLOCK * tid;
                    simd<float, HAD_BLOCK> hv;
                    #pragma unroll
                    for (int k = 0; k < HAD_BLOCK / 64; k++) {
                        hv.template select<64, 1>(64 * k) =
                            slm_block_load<float, 64>((uint32_t)((boff + 64 * k) * sizeof(float)));
                    }
                    #pragma unroll
                    for (int k = 0; k < HAD_BLOCK / 64; k++) {
                        simd<float, 64> s =
                            block_load<float, 64>(signs + boff + 64 * k, properties{alignment<16>});
                        hv.template select<64, 1>(64 * k) *= s;
                    }
                    had_fwht_1024(hv);
                    #pragma unroll
                    for (int k = 0; k < HAD_BLOCK / 64; k++) {
                        hv.template select<64, 1>(64 * k) *= (1.0f / 32.0f);
                    }
                    float* drow = rot + (size_t)row * ncols + boff;
                    #pragma unroll
                    for (int k = 0; k < HAD_BLOCK / 64; k++) {
                        block_store<float, 64>(drow + 64 * k, hv.template select<64, 1>(64 * k).read(),
                                               properties{alignment<16>});
                    }
                }
            });
    });
    return 0;
}

} // namespace

// t265 glue Stage 2 (see fused_add_norm_rot_impl): laiath_fused_add_rms_norm_bf16_f32out then
// laiath_esimd_hadamard_rotate_oop(normed_f32 -> rot), bit for bit, one launch.
// rc: 0 ok, -4 bad args / overlap, -5 shape off the fused path (width % 1024 != 0 or
// width > 8192: keep the chain), -1..-3 exception.
extern "C" LAIATH_API
int laiath_fused_add_rms_norm_bf16_f32out_rot(uint16_t* hidden, const uint16_t* attn_out,
                                              const float* weight, uint16_t* normed,
                                              float* normed_f32, float* rot, const float* signs,
                                              int nrows, int ncols, float eps)
{
    try {
        return fused_add_norm_rot_impl<false>(hidden, attn_out, nullptr, nullptr, weight, normed,
                                              normed_f32, rot, signs, nrows, ncols, eps);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_bf16_f32out_rot error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_bf16_f32out_rot error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_bf16_f32out_rot unknown foreign exception\n");
        return -3;
    }
}

// t265 glue Stage 2: laiath_fused_add_rms_norm_f32add_bf16_f32out then
// laiath_esimd_hadamard_rotate_oop(normed_f32 -> rot), bit for bit, one launch. Same rc contract.
extern "C" LAIATH_API
int laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(uint16_t* hidden, const float* add_f32,
                                                     const float* weight, uint16_t* normed,
                                                     float* normed_f32, uint16_t* add_bf16,
                                                     float* rot, const float* signs,
                                                     int nrows, int ncols, float eps)
{
    try {
        return fused_add_norm_rot_impl<true>(hidden, nullptr, add_f32, add_bf16, weight, normed,
                                             normed_f32, rot, signs, nrows, ncols, eps);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_f32add_bf16_f32out_rot error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_f32add_bf16_f32out_rot error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fused_add_rms_norm_f32add_bf16_f32out_rot unknown foreign exception\n");
        return -3;
    }
}

// Item D2: rot = forward K3 rotate (no permutation) of sigmoid(gate) * f32(o_bf16),
// bit-identical to bf16_to_f32_copy -> esimd_sigmoid -> esimd_mul -> hadamard_rotate_oop.
// `stage` null or n_rows x width u16 receiving the bf16 RNE copy of rot (item C layout).
// 0 = done; -4 invalid args / overlap; -1..-3 exception (the caller runs the chain).
extern "C" LAIATH_API
int laiath_esimd_fa_gate_hadamard_stage(const uint16_t* o_bf16, const float* gate, float* rot,
                                        uint16_t* stage, const float* signs, int n_rows,
                                        int width)
{
    try {
        return fa_gate_had_impl(o_bf16, gate, rot, stage, signs, n_rows, width);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_fa_gate_hadamard_stage error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_fa_gate_hadamard_stage error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_fa_gate_hadamard_stage unknown foreign exception\n");
        return -3;
    }
}

// Item D1: rot = forward K3 rotate with the gdn_v_grouped gather (perm_hd must be 128)
// of rms_norm_swiglu_f32_gdn(x, weight, gate) (heads of 128 columns, eps), without
// writing the norm/swiglu output. `stage` null or n_rows x width u16 (bf16 RNE of rot).
// Same return contract as laiath_esimd_fa_gate_hadamard_stage.
extern "C" LAIATH_API
int laiath_esimd_gdn_norm_swiglu_hadamard_stage(const float* x, const float* weight,
                                                const float* gate, float* rot, uint16_t* stage,
                                                const float* signs, int n_rows, int width,
                                                int perm_hd, int perm_nk, int perm_rep,
                                                float eps)
{
    try {
        return gdn_norm_had_impl(x, weight, gate, rot, stage, signs, n_rows, width, perm_hd,
                                 perm_nk, perm_rep, eps);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_norm_swiglu_hadamard_stage error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_norm_swiglu_hadamard_stage error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_norm_swiglu_hadamard_stage unknown foreign exception\n");
        return -3;
    }
}

// Fused prefill residual add + RMSNorm + bf16 cast + forward K3 rotate (item B,
// see fused_norm_rot_row_block). `delta` / `normed_bf16` may be null (no add /
// no bf16 copy). Rows [nrows, rot_rows) are rotated from `normed` as-is.
// Returns 0 on success; non-zero (-4 invalid args / overlap, -1..-3 exception)
// means the caller runs the unfused chain.
extern "C" LAIATH_API
int laiath_esimd_add_rms_norm_hadamard(float* hidden, const float* delta, const float* weight,
                                       float* normed, uint16_t* normed_bf16, float* rot,
                                       const float* signs, int nrows, int rot_rows, int width,
                                       float eps)
{
    try {
        return fused_norm_rot_impl(hidden, delta, weight, normed, normed_bf16, rot, nullptr,
                                   signs, nrows, rot_rows, width, eps);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add_rms_norm_hadamard error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add_rms_norm_hadamard error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_add_rms_norm_hadamard unknown foreign exception\n");
        return -3;
    }
}

// Item C: laiath_esimd_add_rms_norm_hadamard + bf16 stage of rot rows [0, rot_rows)
// into `stage` (row-major [rot_rows][width] u16, the layout and conversion of the
// LGRF PTQ1_0 GEMM's stage_x_bf16). `stage` must be non-null, 16-byte aligned and
// disjoint from every other range. Same return contract.
extern "C" LAIATH_API
int laiath_esimd_add_rms_norm_hadamard_stage(float* hidden, const float* delta,
                                             const float* weight, float* normed,
                                             uint16_t* normed_bf16, float* rot, uint16_t* stage,
                                             const float* signs, int nrows, int rot_rows,
                                             int width, float eps)
{
    if (stage == nullptr) return -4;
    try {
        return fused_norm_rot_impl(hidden, delta, weight, normed, normed_bf16, rot, stage,
                                   signs, nrows, rot_rows, width, eps);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add_rms_norm_hadamard_stage error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add_rms_norm_hadamard_stage error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_add_rms_norm_hadamard_stage unknown foreign exception\n");
        return -3;
    }
}

// Item C: laiath_esimd_swiglu_hadamard_rotate + bf16 stage of dst into `stage`
// (row-major [n_rows][width] u16). Same return contract.
extern "C" LAIATH_API
int laiath_esimd_swiglu_hadamard_rotate_stage(const float* gate, const float* up, float* dst,
                                              uint16_t* stage, const float* signs, int n_rows,
                                              int width, int block)
{
    try {
        return swiglu_hadamard_rotate_stage_impl(gate, up, dst, stage, signs, n_rows, width,
                                                 block);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_hadamard_rotate_stage error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_hadamard_rotate_stage error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_hadamard_rotate_stage unknown foreign exception\n");
        return -3;
    }
}

// Fused dense FFN-down input: dst = forward signed blockwise-1024 FWHT of
// SwiGLU(gate, up), out of place, without materializing the SwiGLU output.
// Returns 0 on success; non-zero (-4 invalid args / overlap) means the caller
// falls back to laiath_esimd_swiglu + laiath_esimd_hadamard_rotate_oop.
extern "C" LAIATH_API
int laiath_esimd_swiglu_hadamard_rotate(const float* gate, const float* up, float* dst,
                                        const float* signs, int n_rows, int width, int block)
{
    try {
        return swiglu_hadamard_rotate_impl(gate, up, dst, signs, n_rows, width, block);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_hadamard_rotate error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_hadamard_rotate error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_hadamard_rotate unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_hadamard_rotate(float* x, const float* signs, int n_rows, int width,
                                 int block, int inverse,
                                 int perm_hd, int perm_nk, int perm_rep)
{
    try {
        return hadamard_rotate_impl(x, x, signs, n_rows, width, block, inverse,
                                    perm_hd, perm_nk, perm_rep);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hadamard_rotate error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hadamard_rotate error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hadamard_rotate unknown foreign exception\n");
        return -3;
    }
}

// Out-of-place form: rotates `src` into `dst` (src untouched), replacing the
// d2d copy + in-place rotate pair. Arithmetic is identical to the in-place entry
// (same kernel body, only the load/store base pointers differ), so outputs are
// bit-identical.
extern "C" LAIATH_API
int laiath_esimd_hadamard_rotate_oop(const float* src, float* dst, const float* signs,
                                     int n_rows, int width, int block, int inverse,
                                     int perm_hd, int perm_nk, int perm_rep)
{
    try {
        return hadamard_rotate_impl(src, dst, signs, n_rows, width, block, inverse,
                                    perm_hd, perm_nk, perm_rep);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hadamard_rotate_oop error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hadamard_rotate_oop error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hadamard_rotate_oop unknown foreign exception\n");
        return -3;
    }
}
