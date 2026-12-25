// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_q4k_gemv_probe.cpp
//
// Standalone copy of the production ESIMD DPAS multi-row Q4_K GEMV kernel
// (skills/kernel/.../gemv-gguf-quant/assets/dpas_multirow/esimd_dpas_ggemv_q4k_lgrf.cpp)
// at the EXACT shape used in the sycl-tla Design Loop run
// (workflow/pilot_cases/q4k_gemv_sycltla_m48_n14336_k4096): M=48, N=14336,
// K=4096, single "expert" (E=1), bf16 in/out, fp32 accumulate.
//
// Purpose: measure this ESIMD kernel's real %-of-DRAM-roofline on this exact
// shape (not the M=1 N=K=4096 numbers already published in the skill), using
// the SAME buffer layout the sycl-tla contract uses (qs[N,K/256,128] u8,
// scales[N,K/256,12] u8 packed-6bit, d/dmin[N,K/256] fp16) and the SAME
// roofline denominator/contract-bytes convention the sycl-tla investigation
// used (587.4 GB/s sustained DRAM BW, 34,799,616 contract bytes -> 59.25 us
// floor), so the two backends' numbers are directly comparable.
//
// KEY DESIGN CHANGE vs the production asset: the asset's own "chunk" concept
// (num_chunks, each capped at M_TILE=16 rows) is built for MoE decode where
// different chunks route to DIFFERENT experts -- using it naively for one
// dense M=48 call against a SINGLE expert means 3 chunks of 16 each re-read
// the FULL N-range weight tensor independently (3x the real DRAM traffic).
// This probe instead does what the skill's own notes call the "M_SUBS"
// single-launch pattern: one kernel launch, one dequant of each weight
// super-block PER THREAD, reused across all 3 M-sub-groups (M_SUBS=3,
// M_SUB=16 each, MSUBS*M_SUB=48) via 3 independent DPAS accumulators fed by
// the SAME a_tile -- so each weight byte is read from DRAM exactly once,
// matching the sycl-tla design's own read-once-per-call cost model.
//
// Build: see build.sh (icpx, -fsycl-targets=spir64_gen -Xs "-device bmg
// -options -doubleGRF", matches the asset's own LGRF build recipe).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <chrono>

namespace esimd  = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int N_TOTAL   = 14336;
static constexpr int K_DIM     = 4096;
static constexpr int M_TOTAL   = 48;

static constexpr int Q4K_BLK_K = 256;                     // super-block K
static constexpr int Q4K_QS    = 128;                     // nibble bytes / super-block
static constexpr int Q4K_SC    = 12;                      // packed sub-scale bytes / super-block
static constexpr int N_TILE    = 8;                       // DPAS N dim
static constexpr int K_SUB     = 16;                      // DPAS K per call
static constexpr int Q4K_SUBS  = 8;                        // sub-blocks / super-block (8 x 32 = 256)
static constexpr int M_SUB     = 16;                       // DPAS M dim per accumulator
static constexpr int M_SUBS    = M_TOTAL / M_SUB;          // 3 for M=48
static_assert(M_TOTAL % M_SUB == 0, "M_TOTAL must be a multiple of M_SUB");
static_assert(K_DIM % Q4K_BLK_K == 0, "K must be a multiple of 256");
static_assert(N_TOTAL % N_TILE == 0, "N must be a multiple of 8");

static constexpr int BLOCKS_PER_ROW = K_DIM / Q4K_BLK_K;   // 16
static constexpr int THREADS        = N_TOTAL / N_TILE;    // 1792

// Cache-defeat rotation (MANDATORY per this repo's convention): weight
// buffer per copy is ~31.5 MiB, already bigger than the measured ~26 MiB L3
// on this box (see skills/HW/bmg-b70/SKILL.md), so N=2 already guarantees a
// full miss on rotation -- use 3 for margin.
static constexpr int NUM_COPIES = 3;
static constexpr double L3_BYTES = 26.0 * 1024 * 1024;

ESIMD_INLINE void decode_q4k_scales(const uint8_t* sc12, float sc[8], float mn[8]) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        sc[j] = (float)(sc12[j] & 63);
        mn[j] = (float)(sc12[j + 4] & 63);
    }
    #pragma unroll
    for (int j = 4; j < 8; j++) {
        int j4 = j - 4;
        sc[j] = (float)((sc12[j + 4] & 0x0F) | ((sc12[j4] >> 6) << 4));
        mn[j] = (float)((sc12[j + 4] >> 4)   | ((sc12[j  ] >> 6) << 4));
    }
}

ESIMD_INLINE simd<bf16, Q4K_BLK_K> dequant_q4k_one_row(
    const uint8_t* qs128, float d, float dmin, const float sc[8], const float mn[8])
{
    using namespace esimd;
    simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qs128);
    simd<bf16, Q4K_BLK_K> w;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        auto chunk = qs.template select<32, 1>(c * 32);
        simd<uint8_t, 32> lo_u = chunk & (uint8_t)0x0F;
        simd<uint8_t, 32> hi_u = chunk >> 4;
        const int s_lo = 2 * c, s_hi = 2 * c + 1;
        const float ds_lo = d * sc[s_lo], dm_lo = dmin * mn[s_lo];
        const float ds_hi = d * sc[s_hi], dm_hi = dmin * mn[s_hi];
        simd<float, 32> lo_f = lo_u, hi_f = hi_u;
        simd<float, 32> lo_w = lo_f * ds_lo - dm_lo;
        simd<float, 32> hi_w = hi_f * ds_hi - dm_hi;
        w.template select<32, 1>(s_lo * 32) = simd<bf16, 32>(lo_w);
        w.template select<32, 1>(s_hi * 32) = simd<bf16, 32>(hi_w);
    }
    return w;
}

// One launch computes ALL 48 M-rows against ALL 14336 N-columns; each weight
// super-block is loaded from DRAM exactly once per thread (per N_TILE), then
// reused for all M_SUBS=3 DPAS accumulators.
void q4k_dpas_kernel(
    const fp16*    __restrict__ d_arr,
    const fp16*    __restrict__ dm_arr,
    const uint8_t* __restrict__ sc_arr,
    const uint8_t* __restrict__ qs_arr,
    const uint16_t* __restrict__ input,   // bf16 [M_TOTAL, K_DIM]
    uint16_t*       __restrict__ output,  // bf16 [M_TOTAL, N_TOTAL]
    sycl::id<1> idx)
{
    using namespace esimd;
    const int tid    = (int)idx[0];
    const int n_base = tid * N_TILE;

    // Per-M-sub row byte offsets into input (bf16).
    simd<uint32_t, M_SUB> m_row_off[M_SUBS];
    #pragma unroll
    for (int s = 0; s < M_SUBS; s++) {
        #pragma unroll
        for (int m = 0; m < M_SUB; m++) {
            int row = s * M_SUB + m;
            m_row_off[s][m] = (uint32_t)((size_t)row * K_DIM * sizeof(uint16_t));
        }
    }

    simd<float, N_TILE * M_SUB> acc[M_SUBS];
    #pragma unroll
    for (int s = 0; s < M_SUBS; s++) acc[s] = 0.0f;

    for (int blk = 0; blk < BLOCKS_PER_ROW; blk++) {
        simd<bf16, N_TILE * Q4K_BLK_K> w_tile;
        #pragma unroll
        for (int nrow = 0; nrow < N_TILE; nrow++) {
            const int n_idx = n_base + nrow;
            const fp16*    d_p  = d_arr  + (size_t)n_idx * BLOCKS_PER_ROW + blk;
            const fp16*    dm_p = dm_arr + (size_t)n_idx * BLOCKS_PER_ROW + blk;
            const uint8_t* sc_p = sc_arr + ((size_t)n_idx * BLOCKS_PER_ROW + blk) * Q4K_SC;
            const uint8_t* qs_p = qs_arr + ((size_t)n_idx * BLOCKS_PER_ROW + blk) * Q4K_QS;
            const float d_v  = (float)(*d_p);
            const float dm_v = (float)(*dm_p);
            float sc_f[8], mn_f[8];
            decode_q4k_scales(sc_p, sc_f, mn_f);
            simd<bf16, Q4K_BLK_K> w_row = dequant_q4k_one_row(qs_p, d_v, dm_v, sc_f, mn_f);
            w_tile.template select<Q4K_BLK_K, 1>(nrow * Q4K_BLK_K) = w_row;
        }

        #pragma unroll
        for (int ksub = 0; ksub < (Q4K_BLK_K / K_SUB); ksub++) {
            simd<bf16, N_TILE * K_SUB> a_tile;
            #pragma unroll
            for (int nrow = 0; nrow < N_TILE; nrow++) {
                a_tile.template select<K_SUB, 1>(nrow * K_SUB) =
                    w_tile.template select<K_SUB, 1>(nrow * Q4K_BLK_K + ksub * K_SUB);
            }
            const uint32_t k_off_bytes =
                (uint32_t)((blk * Q4K_BLK_K + ksub * K_SUB) * sizeof(uint16_t));

            #pragma unroll
            for (int s = 0; s < M_SUBS; s++) {
                simd<uint32_t, M_SUB * 8> raw_u32 =
                    xesimd::lsc_gather<uint32_t, 8,
                        xesimd::lsc_data_size::u32,
                        xesimd::cache_hint::cached,
                        xesimd::cache_hint::cached,
                        M_SUB, uint32_t>(
                        reinterpret_cast<const uint32_t*>(input),
                        m_row_off[s] + k_off_bytes);
                simd<bf16, M_SUB * K_SUB> b_tile = raw_u32.template bit_cast_view<bf16>();
                acc[s] = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(acc[s], b_tile, a_tile);
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < M_SUBS; s++) {
        simd<bf16, N_TILE * M_SUB> acc_bf = convert<bf16>(acc[s]);
        simd<uint16_t, N_TILE * M_SUB> acc_u16 = acc_bf.template bit_cast_view<uint16_t>();
        #pragma unroll
        for (int mj = 0; mj < M_SUB; mj++) {
            simd<uint16_t, N_TILE> row;
            #pragma unroll
            for (int ni = 0; ni < N_TILE; ni++) row[ni] = acc_u16[ni * M_SUB + mj];
            const int m_global = s * M_SUB + mj;
            block_store<uint16_t, N_TILE>(output + (size_t)m_global * N_TOTAL + n_base, row);
        }
    }
}

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    // round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7FFF + lsb;
    return (uint16_t)(u >> 16);
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::enable_profiling{});
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    printf("ESIMD DPAS Q4_K GEMV probe: M=%d N=%d K=%d (M_SUBS=%d x M_SUB=%d, N_TILE=%d)\n",
           M_TOTAL, N_TOTAL, K_DIM, M_SUBS, M_SUB, N_TILE);

    const size_t d_elems  = (size_t)N_TOTAL * BLOCKS_PER_ROW;
    const size_t sc_bytes = d_elems * Q4K_SC;
    const size_t qs_bytes = d_elems * Q4K_QS;
    const size_t in_bytes  = (size_t)M_TOTAL * K_DIM * 2;
    const size_t out_bytes = (size_t)M_TOTAL * N_TOTAL * 2;

    double weight_copy_bytes = (double)(d_elems * 2 * 2 + sc_bytes + qs_bytes);
    printf("Per-copy weight bytes: %.2f MiB (L3 ~%.1f MiB -> rotation copies=%d)\n",
           weight_copy_bytes / (1024.0*1024.0), L3_BYTES/(1024.0*1024.0), NUM_COPIES);

    std::vector<fp16*>    d_p(NUM_COPIES), dm_p(NUM_COPIES);
    std::vector<uint8_t*> sc_p(NUM_COPIES), qs_p(NUM_COPIES);
    for (int c = 0; c < NUM_COPIES; c++) {
        d_p[c]  = (fp16*)sycl::malloc_device(d_elems * 2, q);
        dm_p[c] = (fp16*)sycl::malloc_device(d_elems * 2, q);
        sc_p[c] = (uint8_t*)sycl::malloc_device(sc_bytes, q);
        qs_p[c] = (uint8_t*)sycl::malloc_device(qs_bytes, q);
    }
    uint16_t* in_d  = (uint16_t*)sycl::malloc_device(in_bytes, q);
    uint16_t* out_d = (uint16_t*)sycl::malloc_device(out_bytes, q);

    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> db(0, 255);
    std::uniform_int_distribution<int> d6(0, 63);
    std::uniform_real_distribution<float> dscale(0.001f, 0.05f);
    std::uniform_real_distribution<float> dact(-1.f, 1.f);

    std::vector<uint8_t> qs_h(qs_bytes), sc_h(sc_bytes);
    std::vector<fp16> d_h(d_elems), dm_h(d_elems);
    std::vector<uint16_t> in_h(M_TOTAL * (size_t)K_DIM), out_h(M_TOTAL * (size_t)N_TOTAL);

    for (auto& v : in_h) v = f32_to_bf16(dact(rng));
    q.memcpy(in_d, in_h.data(), in_bytes).wait();

    // Fill NUM_COPIES independent weight sets; keep copy 0's host arrays for the CPU reference.
    std::vector<uint8_t> qs_ref, sc_ref; std::vector<fp16> d_ref, dm_ref;
    for (int c = 0; c < NUM_COPIES; c++) {
        for (auto& v : qs_h) v = (uint8_t)db(rng);
        for (auto& v : sc_h) v = (uint8_t)db(rng);   // 6-bit fields decoded with &63/masks below, any byte is legal input
        for (auto& v : d_h)  v = (fp16)dscale(rng);
        for (auto& v : dm_h) v = (fp16)dscale(rng);
        q.memcpy(qs_p[c], qs_h.data(), qs_bytes);
        q.memcpy(sc_p[c], sc_h.data(), sc_bytes);
        q.memcpy(d_p[c],  d_h.data(),  d_elems * 2);
        q.memcpy(dm_p[c], dm_h.data(), d_elems * 2);
        if (c == 0) { qs_ref = qs_h; sc_ref = sc_h; d_ref = d_h; dm_ref = dm_h; }
    }
    q.wait();

    auto launch = [&](int c) {
        fp16*    d_c  = d_p[c];
        fp16*    dm_c = dm_p[c];
        uint8_t* sc_c = sc_p[c];
        uint8_t* qs_c = qs_p[c];
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(THREADS), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                q4k_dpas_kernel(d_c, dm_c, sc_c, qs_c, in_d, out_d, idx);
            });
        });
    };

    // ---- Correctness (copy 0 vs independent CPU reference) ----
    launch(0).wait();
    q.memcpy(out_h.data(), out_d, out_bytes).wait();

    std::vector<float> ref(M_TOTAL * (size_t)N_TOTAL, 0.f);
    for (int n = 0; n < N_TOTAL; n++) {
        for (int blk = 0; blk < BLOCKS_PER_ROW; blk++) {
            const uint8_t* sc_pp = sc_ref.data() + ((size_t)n * BLOCKS_PER_ROW + blk) * Q4K_SC;
            const uint8_t* qs_pp = qs_ref.data() + ((size_t)n * BLOCKS_PER_ROW + blk) * Q4K_QS;
            float d_v  = (float)d_ref[(size_t)n * BLOCKS_PER_ROW + blk];
            float dm_v = (float)dm_ref[(size_t)n * BLOCKS_PER_ROW + blk];
            float sc_f[8], mn_f[8];
            decode_q4k_scales(sc_pp, sc_f, mn_f);
            for (int s = 0; s < Q4K_SUBS; s++) {
                float ds = d_v * sc_f[s], dm = dm_v * mn_f[s];
                for (int i = 0; i < 32; i++) {
                    int kk = blk * Q4K_BLK_K + s * 32 + i;
                    uint8_t byte = qs_pp[(s/2)*32 + i];
                    uint8_t nib = (s % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                    // GPU truncates the dequantized weight to bf16 before DPAS
                    // (simd<bf16,32> conversion in dequant_q4k_one_row) -- match
                    // that precision here so the reference isolates logic bugs
                    // from expected bf16-truncation noise.
                    float w = bf16_to_f32(f32_to_bf16(ds * (float)nib - dm));
                    for (int m = 0; m < M_TOTAL; m++) {
                        float a = bf16_to_f32(in_h[(size_t)m * K_DIM + kk]);
                        ref[(size_t)m * N_TOTAL + n] += w * a;
                    }
                }
            }
        }
    }

    int nan_cnt = 0, fail_cnt = 0; float max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        float g = bf16_to_f32(out_h[i]), r = ref[i];
        if (std::isnan(g)) { nan_cnt++; continue; }
        float ad = std::abs(g - r);
        float rd = std::abs(r) > 1e-6f ? ad / std::abs(r) : ad;
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        if (ad > 1.f && rd > 0.05f) fail_cnt++;
    }
    printf("Correctness: NaN=%d fail=%d/%zu max_abs=%.4f max_rel=%.4f\n",
           nan_cnt, fail_cnt, ref.size(), max_abs, max_rel);
    if (nan_cnt > 0 || fail_cnt > (int)(ref.size() * 0.03)) { printf("CORRECTNESS FAILED\n"); return 1; }

    // ---- Timing (cache-defeat rotation across NUM_COPIES) ----
    constexpr int WU = 20, IT = 300;
    for (int i = 0; i < WU; i++) launch(i % NUM_COPIES).wait();

    std::vector<double> times;
    for (int i = 0; i < IT; i++) {
        int c = i % NUM_COPIES;
        auto e = launch(c);
        e.wait();
        auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1 - t0) / 1000.0);
    }
    std::sort(times.begin(), times.end());
    double med = times[IT/2];

    double contract_bytes = (double)in_bytes + (double)qs_bytes + (double)sc_bytes
                           + (double)(d_elems*2) + (double)(d_elems*2) + (double)out_bytes;
    double bw = contract_bytes / (med * 1e-6) / 1e9;
    const double DRAM_ROOFLINE_GBPS = 587.4;
    printf("Median: %.2f us  P10=%.2f  P90=%.2f\n", med, times[IT/10], times[IT*9/10]);
    printf("Contract bytes: %.2f MB (%.2f MiB)\n", contract_bytes/1e6, contract_bytes/1024.0/1024.0);
    printf("ESIMD_Q4K_GEMV_RESULT median_us=%.3f bw_gbs=%.2f roofline_pct=%.2f roofline_floor_us=%.3f\n",
           med, bw, bw/DRAM_ROOFLINE_GBPS*100.0, contract_bytes/(DRAM_ROOFLINE_GBPS*1e9)*1e6);

    for (int c = 0; c < NUM_COPIES; c++) {
        sycl::free(d_p[c], q); sycl::free(dm_p[c], q); sycl::free(sc_p[c], q); sycl::free(qs_p[c], q);
    }
    sycl::free(in_d, q); sycl::free(out_d, q);
    return 0;
}
