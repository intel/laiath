// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_q4k_gemv_msub_probe.cpp
//
// LAIATH production's `submit_q4_k_soa_bf16in_m` / `dispatch_q4_k_bf16in_m`
// (laiath-kernels/sycl/esimd_dequant_matvec.cpp) at this repo's target shape
// (M=48, N=14336, K=4096). This is NOT the naive "batch M into one big
// per-thread accumulator array" idea tried earlier (esimd_q4k_gemv_scalar_probe.cpp,
// 9.7% roofline) -- that used a full 256-wide tree-reduce PER (M row, block),
// which is what a from-scratch attempt gets wrong. The production design:
//
//   1. GRID-SPLIT over the M axis at a hard cap M_SUB<=8, not one thread
//      holding all 48 accumulators -- LAIATH's own measurement found the
//      naive constant-M_MAX=15 design spills to scratch (m=9: 7022us vs
//      m=8: 1889us, a 3.7x cliff for ONE extra row). M_SUB is a per-work-item
//      accumulator count (simd<float,32> x M_SUB), not the full M; the m
//      axis above M_SUB is split across independent grid groups
//      (n_subs = ceil(m/M_SUB)) that redundantly re-read the same row's
//      weight bytes CONCURRENTLY (same wall-clock window -> L1/L2 hits, not
//      DRAM re-fetch), so DRAM traffic stays ~1x despite M_SUB<48.
//   2. Per super-block: decode scales ONCE, dequantize ONCE into 8
//      simd<float,32> chunks (w0..w7), then FMA-accumulate (not reduce!)
//      those into M_SUB persistent per-lane accumulators, one FMA per (row,
//      chunk) -- only ONE final detail::sum<float,float,32> reduction per M
//      row at the very end. This is the piece the from-scratch scalar
//      attempt got wrong (it called a full 256-wide reduce 48 times/block).
//   3. Batched metadata loads: ONE block_load for BLOCKS_PER_ITER*12 packed
//      scale bytes + ONE each for d/dmin, instead of scalar per-block reads
//      (measured 1.24-1.36x on the source box; adopted here unconditionally
//      since it's a pure win with no measured downside).
//   4. M_SUB loop uses "clamp instead of break" (jr = j<n_valid ? j : 0) so
//      the trip count stays a compile-time constant and fully unrolls --
//      required for acc_v[] to become named registers instead of an
//      indirectly-addressed (and much slower) array.
//
// K=4096 selects VL=512/K_SPLIT=4 in the source dispatch table (ncols>=4096
// && ncols%2048==0); ROWS=4 throughout. M_SUB=8 (the production-safe cap;
// M=48 -> n_subs=6).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>

using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int N_TOTAL = 14336;
static constexpr int K_DIM   = 4096;
static constexpr int M_TOTAL = 48;

static constexpr int QK_K = 256;
static constexpr int ROWS = 4;
static constexpr int VL   = 512;
static constexpr int K_SPLIT = 4;
static constexpr int M_SUB = 8;
static constexpr int BLOCKS_PER_ITER = VL / QK_K;   // 2

static constexpr int NUM_COPIES = 3;
static constexpr double L3_BYTES = 26.0 * 1024 * 1024;

static inline void decode_q4k_scales_vec(simd<uint8_t, 12> b12, float sc[8], float mn[8]) {
    simd<uint8_t, 4> s0_3  = b12.select<4, 1>(0);
    simd<uint8_t, 4> s4_7  = b12.select<4, 1>(4);
    simd<uint8_t, 4> s8_11 = b12.select<4, 1>(8);

    simd<uint8_t, 4> sc03 = s0_3 & (uint8_t)63;
    simd<uint8_t, 4> mn03 = s4_7 & (uint8_t)63;
    simd<uint8_t, 4> sc47 = (s8_11 & (uint8_t)0x0F) | simd<uint8_t, 4>((s0_3 >> 6) << 4);
    simd<uint8_t, 4> mn47 = (s8_11 >> 4)            | simd<uint8_t, 4>((s4_7 >> 6) << 4);

    simd<float, 4> sc03_f = convert<float>(simd<int32_t, 4>(sc03));
    simd<float, 4> mn03_f = convert<float>(simd<int32_t, 4>(mn03));
    simd<float, 4> sc47_f = convert<float>(simd<int32_t, 4>(sc47));
    simd<float, 4> mn47_f = convert<float>(simd<int32_t, 4>(mn47));

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        sc[j]     = sc03_f[j];
        mn[j]     = mn03_f[j];
        sc[j + 4] = sc47_f[j];
        mn[j + 4] = mn47_f[j];
    }
}

static inline void q4k_block_decode_bf16in_sc(
    const float sc[8], const float mn[8],
    simd<uint8_t, 64> qs_a, simd<uint8_t, 64> qs_b,
    float d_val, float dmin_val,
    simd<float, 32>& w0, simd<float, 32>& w1,
    simd<float, 32>& w2, simd<float, 32>& w3,
    simd<float, 32>& w4, simd<float, 32>& w5,
    simd<float, 32>& w6, simd<float, 32>& w7)
{
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        w0 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w1 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w0 = w0 * (d_val * sc[0]) - dmin_val * mn[0];
        w1 = w1 * (d_val * sc[1]) - dmin_val * mn[1];
    }
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        w2 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w3 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w2 = w2 * (d_val * sc[2]) - dmin_val * mn[2];
        w3 = w3 * (d_val * sc[3]) - dmin_val * mn[3];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        w4 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w5 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w4 = w4 * (d_val * sc[4]) - dmin_val * mn[4];
        w5 = w5 * (d_val * sc[5]) - dmin_val * mn[5];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        w6 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w7 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w6 = w6 * (d_val * sc[6]) - dmin_val * mn[6];
        w7 = w7 * (d_val * sc[7]) - dmin_val * mn[7];
    }
}

static inline void q4k_block_accum_decoded(
    simd<float, 32> w0, simd<float, 32> w1, simd<float, 32> w2, simd<float, 32> w3,
    simd<float, 32> w4, simd<float, 32> w5, simd<float, 32> w6, simd<float, 32> w7,
    simd<float, 64> in0, simd<float, 64> in1, simd<float, 64> in2, simd<float, 64> in3,
    simd<float, 32>& acc)
{
    acc += w0 * in0.select<32, 1>(0);
    acc += w1 * in0.select<32, 1>(32);
    acc += w2 * in1.select<32, 1>(0);
    acc += w3 * in1.select<32, 1>(32);
    acc += w4 * in2.select<32, 1>(0);
    acc += w5 * in2.select<32, 1>(32);
    acc += w6 * in3.select<32, 1>(0);
    acc += w7 * in3.select<32, 1>(32);
}

static inline void q4k_block_accum_m_sc(
    const float sc[8], const float mn[8],
    simd<uint8_t, 64> qs_a, simd<uint8_t, 64> qs_b,
    float d_val, float dmin_val,
    const uint16_t* act_blk, int ncols, int n_valid,
    simd<float, 32> (&acc_v)[M_SUB])
{
    simd<float, 32> w0, w1, w2, w3, w4, w5, w6, w7;
    q4k_block_decode_bf16in_sc(sc, mn, qs_a, qs_b, d_val, dmin_val, w0, w1, w2, w3, w4, w5, w6, w7);

    #pragma unroll
    for (int j = 0; j < M_SUB; j++) {
        const int jr = (j < n_valid) ? j : 0;
        const bf16* ib = reinterpret_cast<const bf16*>(act_blk + (size_t)jr * ncols);
        simd<float, 64> x0 = block_load<bf16, 64>(ib + 0 * 64);
        simd<float, 64> x1 = block_load<bf16, 64>(ib + 1 * 64);
        simd<float, 64> x2 = block_load<bf16, 64>(ib + 2 * 64);
        simd<float, 64> x3 = block_load<bf16, 64>(ib + 3 * 64);
        q4k_block_accum_decoded(w0, w1, w2, w3, w4, w5, w6, w7, x0, x1, x2, x3, acc_v[j]);
    }
}

static void submit_q4_k_soa_bf16in_m(
    sycl::queue& queue,
    const fp16* d_base, const fp16* dmin_base,
    const uint8_t* scales_base, const uint8_t* qs_base,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m)
{
    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int n_subs         = (m + M_SUB - 1) / M_SUB;
    const int global_size    = n_subs * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_SUB * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int m_sub    = group_id / num_groups;
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;

                const int m_base  = m_sub * M_SUB;
                const int n_valid = m - m_base;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                simd<float, 32> acc_v[M_SUB];
                #pragma unroll
                for (int j = 0; j < M_SUB; j++) acc_v[j] = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            simd<uint8_t, BLOCKS_PER_ITER * 12> sc_vec =
                                block_load<uint8_t, BLOCKS_PER_ITER * 12>(
                                    scales_base + (size_t)n * blocks_per_row * 12 + blk_base * 12,
                                    properties{alignment<1>});
                            simd<fp16, BLOCKS_PER_ITER> d_h =
                                block_load<fp16, BLOCKS_PER_ITER>(
                                    d_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<fp16, BLOCKS_PER_ITER> dmin_h =
                                block_load<fp16, BLOCKS_PER_ITER>(
                                    dmin_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<float, BLOCKS_PER_ITER> d_f    = d_h;
                            simd<float, BLOCKS_PER_ITER> dmin_f = dmin_h;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);

                                float sc[8], mn[8];
                                decode_q4k_scales_vec(sc_vec.template select<12, 1>(b * 12), sc, mn);
                                q4k_block_accum_m_sc(
                                    sc, mn, qs_a, qs_b, d_f[b], dmin_f[b],
                                    input + (size_t)m_base * ncols + k_base + b * QK_K,
                                    ncols, n_valid, acc_v);
                            }
                        }
                    }
                }

                #pragma unroll
                for (int j = 0; j < M_SUB; j++) {
                    if (j >= n_valid) break;
                    float s = detail::sum<float, float, 32>(acc_v[j]);
                    uint32_t slm_off = ((row_tid * M_SUB + j) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int j = 0; j < M_SUB; j++) {
                            if (j >= n_valid) break;
                            uint32_t slm_base = (row_tid * M_SUB + j) * K_SPLIT * (uint32_t)sizeof(float);
                            float result;
                            if constexpr (K_SPLIT == 1) {
                                simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                                result = r[0];
                            } else if constexpr (K_SPLIT == 2) {
                                simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                                result = r[0] + r[1];
                            } else {
                                simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                                result = reduce<float>(r, std::plus<>());
                            }
                            output[(size_t)(m_base + j) * nrows + n] = result;
                        }
                    }
                }
            });
    });
}

static float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f,&u,4); return f; }
static uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u,&f,4);
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7FFF + lsb;
    return (uint16_t)(u >> 16);
}

int main() {
    static_assert(K_DIM % (VL * K_SPLIT) == 0, "batched-metadata load safety invariant");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::enable_profiling{});
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    printf("ESIMD M_SUB-grid-split Q4_K GEMV probe: M=%d N=%d K=%d ROWS=%d VL=%d K_SPLIT=%d M_SUB=%d (n_subs=%d)\n",
           M_TOTAL, N_TOTAL, K_DIM, ROWS, VL, K_SPLIT, M_SUB, (M_TOTAL + M_SUB - 1) / M_SUB);

    const int blocks_per_row = K_DIM / QK_K;
    const size_t d_elems  = (size_t)N_TOTAL * blocks_per_row;
    const size_t sc_bytes = d_elems * 12;
    const size_t qs_bytes = d_elems * 128;
    const size_t in_bytes  = (size_t)M_TOTAL * K_DIM * 2;
    const size_t out_bytes = (size_t)M_TOTAL * N_TOTAL * 4;

    double weight_copy_bytes = (double)(d_elems*2*2 + sc_bytes + qs_bytes);
    printf("Per-copy weight bytes: %.2f MiB (L3 ~%.1f MiB -> rotation copies=%d)\n",
           weight_copy_bytes/(1024.0*1024.0), L3_BYTES/(1024.0*1024.0), NUM_COPIES);

    std::vector<fp16*> d_p(NUM_COPIES), dm_p(NUM_COPIES);
    std::vector<uint8_t*> sc_p(NUM_COPIES), qs_p(NUM_COPIES);
    for (int c = 0; c < NUM_COPIES; c++) {
        d_p[c]  = (fp16*)sycl::malloc_device(d_elems*2, q);
        dm_p[c] = (fp16*)sycl::malloc_device(d_elems*2, q);
        sc_p[c] = (uint8_t*)sycl::malloc_device(sc_bytes, q);
        qs_p[c] = (uint8_t*)sycl::malloc_device(qs_bytes, q);
    }
    uint16_t* in_d = (uint16_t*)sycl::malloc_device(in_bytes, q);
    float*    out_d = (float*)sycl::malloc_device(out_bytes, q);

    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> db(0, 255);
    std::uniform_real_distribution<float> dscale(0.001f, 0.05f);
    std::uniform_real_distribution<float> dact(-1.f, 1.f);

    std::vector<uint8_t> qs_h(qs_bytes), sc_h(sc_bytes);
    std::vector<fp16> d_h(d_elems), dm_h(d_elems);
    std::vector<uint16_t> in_h((size_t)M_TOTAL*K_DIM);
    std::vector<float> out_h((size_t)M_TOTAL*N_TOTAL);

    for (auto& v : in_h) v = f32_to_bf16(dact(rng));
    q.memcpy(in_d, in_h.data(), in_bytes).wait();

    std::vector<uint8_t> qs_ref, sc_ref; std::vector<fp16> d_ref, dm_ref;
    for (int c = 0; c < NUM_COPIES; c++) {
        for (auto& v : qs_h) v = (uint8_t)db(rng);
        for (auto& v : sc_h) v = (uint8_t)db(rng);
        for (auto& v : d_h)  v = (fp16)dscale(rng);
        for (auto& v : dm_h) v = (fp16)dscale(rng);
        q.memcpy(qs_p[c], qs_h.data(), qs_bytes);
        q.memcpy(sc_p[c], sc_h.data(), sc_bytes);
        q.memcpy(d_p[c],  d_h.data(),  d_elems*2);
        q.memcpy(dm_p[c], dm_h.data(), d_elems*2);
        if (c == 0) { qs_ref = qs_h; sc_ref = sc_h; d_ref = d_h; dm_ref = dm_h; }
    }
    q.wait();

    // NOTE: launch_ev below is a profiling-instrumented inline re-expansion of
    // submit_q4_k_soa_bf16in_m's kernel body (defined above for readability/
    // documentation, but not called directly -- q.submit must be called here
    // to capture its sycl::event for command_start/command_end profiling).
    auto launch_ev = [&](int c) {
        fp16* d_c = d_p[c]; fp16* dm_c = dm_p[c];
        uint8_t* sc_c = sc_p[c]; uint8_t* qs_c = qs_p[c];
        const int blocks_per_row_l = K_DIM / QK_K;
        const int K_PER_THREAD   = K_DIM / K_SPLIT;
        const int num_groups     = (N_TOTAL + ROWS - 1) / ROWS;
        const int local_size     = ROWS * K_SPLIT;
        const int n_subs         = (M_TOTAL + M_SUB - 1) / M_SUB;
        const int global_size    = n_subs * num_groups * local_size;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(global_size, local_size),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    constexpr int SLM_SIZE = ROWS * K_SPLIT * M_SUB * (int)sizeof(float);
                    slm_init(SLM_SIZE);
                    const int local_id = (int)it.get_local_id(0);
                    const int group_id = (int)it.get_group(0);
                    const int m_sub    = group_id / num_groups;
                    const int wg       = group_id % num_groups;
                    const int n_start  = wg * ROWS;
                    if (n_start >= N_TOTAL) return;
                    const int m_base  = m_sub * M_SUB;
                    const int n_valid = M_TOTAL - m_base;
                    const int k_tid   = local_id % K_SPLIT;
                    const int row_tid = local_id / K_SPLIT;

                    simd<float, 32> acc_v[M_SUB];
                    #pragma unroll
                    for (int j = 0; j < M_SUB; j++) acc_v[j] = 0.0f;

                    if (row_tid < ROWS) {
                        const int n = n_start + row_tid;
                        if (n < N_TOTAL) {
                            const int k_start = k_tid * K_PER_THREAD;
                            const int k_end   = k_start + K_PER_THREAD;
                            for (int k_base = k_start; k_base < k_end; k_base += VL) {
                                const int blk_base = k_base / QK_K;
                                simd<uint8_t, BLOCKS_PER_ITER * 12> sc_vec =
                                    block_load<uint8_t, BLOCKS_PER_ITER * 12>(
                                        sc_c + (size_t)n * blocks_per_row_l * 12 + blk_base * 12,
                                        properties{alignment<1>});
                                simd<fp16, BLOCKS_PER_ITER> d_h2 =
                                    block_load<fp16, BLOCKS_PER_ITER>(
                                        d_c + (size_t)n * blocks_per_row_l + blk_base, properties{alignment<2>});
                                simd<fp16, BLOCKS_PER_ITER> dmin_h2 =
                                    block_load<fp16, BLOCKS_PER_ITER>(
                                        dm_c + (size_t)n * blocks_per_row_l + blk_base, properties{alignment<2>});
                                simd<float, BLOCKS_PER_ITER> d_f    = d_h2;
                                simd<float, BLOCKS_PER_ITER> dmin_f = dmin_h2;

                                #pragma unroll
                                for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                    const int blk = blk_base + b;
                                    const uint8_t* qs_pp = qs_c + (size_t)n * blocks_per_row_l * 128 + blk * 128;
                                    simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_pp + 0);
                                    simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_pp + 64);
                                    float sc[8], mn[8];
                                    decode_q4k_scales_vec(sc_vec.template select<12, 1>(b * 12), sc, mn);
                                    q4k_block_accum_m_sc(
                                        sc, mn, qs_a, qs_b, d_f[b], dmin_f[b],
                                        in_d + (size_t)m_base * K_DIM + k_base + b * QK_K,
                                        K_DIM, n_valid, acc_v);
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int j = 0; j < M_SUB; j++) {
                        if (j >= n_valid) break;
                        float s = detail::sum<float, float, 32>(acc_v[j]);
                        uint32_t slm_off = ((row_tid * M_SUB + j) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                        simd<float, 1> sv = s;
                        slm_block_store<float, 1>(slm_off, sv);
                    }
                    barrier();

                    if (k_tid == 0 && row_tid < ROWS) {
                        const int n = n_start + row_tid;
                        if (n < N_TOTAL) {
                            #pragma unroll
                            for (int j = 0; j < M_SUB; j++) {
                                if (j >= n_valid) break;
                                uint32_t slm_base = (row_tid * M_SUB + j) * K_SPLIT * (uint32_t)sizeof(float);
                                float result;
                                if constexpr (K_SPLIT == 1) {
                                    simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                                    result = r[0];
                                } else if constexpr (K_SPLIT == 2) {
                                    simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                                    result = r[0] + r[1];
                                } else {
                                    simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                                    result = reduce<float>(r, std::plus<>());
                                }
                                out_d[(size_t)(m_base + j) * N_TOTAL + n] = result;
                            }
                        }
                    }
                });
        });
    };

    launch_ev(0).wait();
    q.memcpy(out_h.data(), out_d, out_bytes).wait();

    std::vector<float> ref((size_t)M_TOTAL*N_TOTAL, 0.f);
    for (int n = 0; n < N_TOTAL; n++) {
        for (int blk = 0; blk < blocks_per_row; blk++) {
            const uint8_t* sc_pp = sc_ref.data() + ((size_t)n*blocks_per_row+blk)*12;
            const uint8_t* qs_pp = qs_ref.data() + ((size_t)n*blocks_per_row+blk)*128;
            float d_v  = (float)d_ref[(size_t)n*blocks_per_row+blk];
            float dm_v = (float)dm_ref[(size_t)n*blocks_per_row+blk];
            float sc[8], mn[8];
            {
                // scalar decode identical to decode_q4k_scales_vec
                for (int j = 0; j < 4; j++) { sc[j] = (float)(sc_pp[j] & 63); mn[j] = (float)(sc_pp[j+4] & 63); }
                for (int j = 4; j < 8; j++) {
                    int j4 = j - 4;
                    sc[j] = (float)((sc_pp[j+4] & 0x0F) | ((sc_pp[j4] >> 6) << 4));
                    mn[j] = (float)((sc_pp[j+4] >> 4)   | ((sc_pp[j] >> 6) << 4));
                }
            }
            for (int s = 0; s < 8; s++) {
                float ds = d_v*sc[s], dm = dm_v*mn[s];
                for (int i = 0; i < 32; i++) {
                    int kk = blk*QK_K + s*32 + i;
                    uint8_t byte = qs_pp[(s/2)*32+i];
                    uint8_t nib = (s%2==0) ? (byte&0x0F) : (byte>>4);
                    // GPU dequant math stays f32 here (w0..w7 are f32, never
                    // truncated to bf16 before the FMA) -- match that.
                    float w = ds*(float)nib - dm;
                    for (int m = 0; m < M_TOTAL; m++) {
                        float a = bf16_to_f32(in_h[(size_t)m*K_DIM+kk]);
                        ref[(size_t)m*N_TOTAL+n] += w*a;
                    }
                }
            }
        }
    }

    int nan_cnt=0, fail_cnt=0; float max_abs=0, max_rel=0;
    for (size_t i = 0; i < ref.size(); i++) {
        float g = out_h[i], r = ref[i];
        if (std::isnan(g)) { nan_cnt++; continue; }
        float ad = std::abs(g-r);
        float rd = std::abs(r) > 1e-6f ? ad/std::abs(r) : ad;
        max_abs = std::max(max_abs, ad); max_rel = std::max(max_rel, rd);
        if (ad > 1.f && rd > 0.05f) fail_cnt++;
    }
    printf("Correctness: NaN=%d fail=%d/%zu max_abs=%.4f max_rel=%.4f\n", nan_cnt, fail_cnt, ref.size(), max_abs, max_rel);
    if (nan_cnt > 0 || fail_cnt > (int)(ref.size()*0.03)) { printf("CORRECTNESS FAILED\n"); return 1; }

    constexpr int WU=20, IT=300;
    for (int i = 0; i < WU; i++) launch_ev(i%NUM_COPIES).wait();
    std::vector<double> times;
    for (int i = 0; i < IT; i++) {
        auto e = launch_ev(i%NUM_COPIES); e.wait();
        auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1-t0)/1000.0);
    }
    std::sort(times.begin(), times.end());
    double med = times[IT/2];
    double contract_bytes = (double)in_bytes + (double)qs_bytes + (double)sc_bytes
                           + (double)(d_elems*2) + (double)(d_elems*2) + (double)((size_t)M_TOTAL*N_TOTAL*2);
    double bw = contract_bytes / (med*1e-6) / 1e9;
    const double DRAM_ROOFLINE_GBPS = 587.4;
    printf("Median: %.2f us  P10=%.2f  P90=%.2f\n", med, times[IT/10], times[IT*9/10]);
    printf("ESIMD_Q4K_MSUB_RESULT median_us=%.3f bw_gbs=%.2f roofline_pct=%.2f roofline_floor_us=%.3f\n",
           med, bw, bw/DRAM_ROOFLINE_GBPS*100.0, contract_bytes/(DRAM_ROOFLINE_GBPS*1e9)*1e6);

    for (int c = 0; c < NUM_COPIES; c++) { sycl::free(d_p[c],q); sycl::free(dm_p[c],q); sycl::free(sc_p[c],q); sycl::free(qs_p[c],q); }
    sycl::free(in_d,q); sycl::free(out_d,q);
    return 0;
}
