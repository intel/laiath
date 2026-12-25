// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_q4k_gemv_scalar_probe.cpp
//
// Alternative to esimd_q4k_gemv_probe.cpp (the DPAS multi-row probe): a
// SCALAR-SIMD batched-M kernel, following gemv-gguf-quant/SKILL.md's own
// dispatch guidance ("DPAS loses on deep-K (K>=4096, DPAS setup not
// amortized)" -- exactly this shape's K=4096) and esimd-quantized-gemv's
// "small-M decode batching" fallback ("batch the M rows into SIMD lanes
// instead of launching M kernels -- amortizes launch/dispatch and keeps
// dequant SIMD").
//
// One thread per N output row. Per super-block: decode scales once, unpack
// + dequant the 256-element weight tile ONCE (full SIMD select, no scalar
// per-element loop per the repo's mandatory dequant rule), then reuse that
// SAME dequantized tile for all M_TOTAL=48 activation dot products -- weight
// DRAM traffic priced once per (row, super-block), matching the contract-
// bytes roofline basis exactly (same as the DPAS probe).
//
// Build: build_scalar.sh (standard 128 GRF -- GEMV is memory-bound, no
// doubleGRF needed, per esimd-quantized-gemv/SKILL.md's own pitfall #1).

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

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
namespace esimd_detail = sycl::ext::intel::esimd::detail;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int N_TOTAL = 14336;
static constexpr int K_DIM   = 4096;
static constexpr int M_TOTAL = 48;

static constexpr int Q4K_BLK_K = 256;
static constexpr int Q4K_QS    = 128;
static constexpr int Q4K_SC    = 12;
static constexpr int Q4K_SUBS  = 8;
static constexpr int BLOCKS_PER_ROW = K_DIM / Q4K_BLK_K;   // 16
static constexpr int ROWS = 4;                             // rows / workgroup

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

void q4k_scalar_batched_kernel(
    const fp16*    __restrict__ d_arr,
    const fp16*    __restrict__ dm_arr,
    const uint8_t* __restrict__ sc_arr,
    const uint8_t* __restrict__ qs_arr,
    const uint16_t* __restrict__ input,   // bf16 [M_TOTAL, K_DIM]
    uint16_t*       __restrict__ output,  // bf16 [M_TOTAL, N_TOTAL]
    sycl::nd_item<1> ndi)
{
    using namespace esimd;
    const int row = ndi.get_group(0) * ROWS + ndi.get_local_id(0);
    if (row >= N_TOTAL) return;

    simd<float, M_TOTAL> acc(0.0f);

    const fp16*    d_row  = d_arr  + (size_t)row * BLOCKS_PER_ROW;
    const fp16*    dm_row = dm_arr + (size_t)row * BLOCKS_PER_ROW;
    const uint8_t* sc_row = sc_arr + (size_t)row * BLOCKS_PER_ROW * Q4K_SC;
    const uint8_t* qs_row = qs_arr + (size_t)row * BLOCKS_PER_ROW * Q4K_QS;

    #pragma unroll
    for (int blk = 0; blk < BLOCKS_PER_ROW; blk++) {
        const float d_v  = (float)d_row[blk];
        const float dm_v = (float)dm_row[blk];
        float sc_f[8], mn_f[8];
        decode_q4k_scales(sc_row + blk * Q4K_SC, sc_f, mn_f);

        simd<uint8_t, Q4K_QS> qs = block_load<uint8_t, Q4K_QS>(qs_row + (size_t)blk * Q4K_QS);
        simd<float, Q4K_BLK_K> weight_f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            auto chunk = qs.template select<32, 1>(c * 32);
            simd<uint8_t, 32> lo_u = chunk & (uint8_t)0x0F;
            simd<uint8_t, 32> hi_u = chunk >> 4;
            const int s_lo = 2 * c, s_hi = 2 * c + 1;
            simd<float, 32> lo_f = lo_u, hi_f = hi_u;
            weight_f.template select<32, 1>(s_lo * 32) = lo_f * (d_v * sc_f[s_lo]) - dm_v * mn_f[s_lo];
            weight_f.template select<32, 1>(s_hi * 32) = hi_f * (d_v * sc_f[s_hi]) - dm_v * mn_f[s_hi];
        }

        // Reuse this ONE dequantized 256-wide weight tile against all 48 M rows.
        #pragma unroll
        for (int m = 0; m < M_TOTAL; m++) {
            simd<uint16_t, Q4K_BLK_K> act_u16 =
                block_load<uint16_t, Q4K_BLK_K>(input + (size_t)m * K_DIM + blk * Q4K_BLK_K);
            simd<bf16, Q4K_BLK_K> act_bf = act_u16.template bit_cast_view<bf16>();
            simd<float, Q4K_BLK_K> act_f = convert<float>(act_bf);
            float dot = esimd_detail::sum<float, float, Q4K_BLK_K>(weight_f * act_f);
            acc[m] += dot;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOTAL; m++) {
        bf16 out_bf = (bf16)acc[m];
        uint16_t out_u16;
        std::memcpy(&out_u16, &out_bf, 2);
        output[(size_t)m * N_TOTAL + row] = out_u16;
    }
}

static float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f,&u,4); return f; }
static uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u,&f,4);
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7FFF + lsb;
    return (uint16_t)(u >> 16);
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::enable_profiling{});
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    printf("ESIMD scalar-batched Q4_K GEMV probe: M=%d N=%d K=%d ROWS=%d\n", M_TOTAL, N_TOTAL, K_DIM, ROWS);

    const size_t d_elems  = (size_t)N_TOTAL * BLOCKS_PER_ROW;
    const size_t sc_bytes = d_elems * Q4K_SC;
    const size_t qs_bytes = d_elems * Q4K_QS;
    const size_t in_bytes  = (size_t)M_TOTAL * K_DIM * 2;
    const size_t out_bytes = (size_t)M_TOTAL * N_TOTAL * 2;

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
    uint16_t* in_d  = (uint16_t*)sycl::malloc_device(in_bytes, q);
    uint16_t* out_d = (uint16_t*)sycl::malloc_device(out_bytes, q);

    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> db(0, 255);
    std::uniform_real_distribution<float> dscale(0.001f, 0.05f);
    std::uniform_real_distribution<float> dact(-1.f, 1.f);

    std::vector<uint8_t> qs_h(qs_bytes), sc_h(sc_bytes);
    std::vector<fp16> d_h(d_elems), dm_h(d_elems);
    std::vector<uint16_t> in_h((size_t)M_TOTAL*K_DIM), out_h((size_t)M_TOTAL*N_TOTAL);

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

    const int NWG = (N_TOTAL + ROWS - 1) / ROWS;
    auto launch = [&](int c) {
        fp16* d_c = d_p[c]; fp16* dm_c = dm_p[c];
        uint8_t* sc_c = sc_p[c]; uint8_t* qs_c = qs_p[c];
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(NWG*ROWS, ROWS),
                [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
                    q4k_scalar_batched_kernel(d_c, dm_c, sc_c, qs_c, in_d, out_d, ndi);
                });
        });
    };

    launch(0).wait();
    q.memcpy(out_h.data(), out_d, out_bytes).wait();

    std::vector<float> ref((size_t)M_TOTAL*N_TOTAL, 0.f);
    for (int n = 0; n < N_TOTAL; n++) {
        for (int blk = 0; blk < BLOCKS_PER_ROW; blk++) {
            const uint8_t* sc_pp = sc_ref.data() + ((size_t)n*BLOCKS_PER_ROW+blk)*Q4K_SC;
            const uint8_t* qs_pp = qs_ref.data() + ((size_t)n*BLOCKS_PER_ROW+blk)*Q4K_QS;
            float d_v  = (float)d_ref[(size_t)n*BLOCKS_PER_ROW+blk];
            float dm_v = (float)dm_ref[(size_t)n*BLOCKS_PER_ROW+blk];
            float sc_f[8], mn_f[8];
            decode_q4k_scales(sc_pp, sc_f, mn_f);
            for (int s = 0; s < Q4K_SUBS; s++) {
                float ds = d_v*sc_f[s], dm = dm_v*mn_f[s];
                for (int i = 0; i < 32; i++) {
                    int kk = blk*Q4K_BLK_K + s*32 + i;
                    uint8_t byte = qs_pp[(s/2)*32+i];
                    uint8_t nib = (s%2==0) ? (byte&0x0F) : (byte>>4);
                    float w = bf16_to_f32(f32_to_bf16(ds*(float)nib - dm));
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
        float g = bf16_to_f32(out_h[i]), r = ref[i];
        if (std::isnan(g)) { nan_cnt++; continue; }
        float ad = std::abs(g-r);
        float rd = std::abs(r) > 1e-6f ? ad/std::abs(r) : ad;
        max_abs = std::max(max_abs, ad); max_rel = std::max(max_rel, rd);
        if (ad > 1.f && rd > 0.05f) fail_cnt++;
    }
    printf("Correctness: NaN=%d fail=%d/%zu max_abs=%.4f max_rel=%.4f\n", nan_cnt, fail_cnt, ref.size(), max_abs, max_rel);
    if (nan_cnt > 0 || fail_cnt > (int)(ref.size()*0.03)) { printf("CORRECTNESS FAILED\n"); return 1; }

    constexpr int WU=20, IT=300;
    for (int i = 0; i < WU; i++) launch(i%NUM_COPIES).wait();
    std::vector<double> times;
    for (int i = 0; i < IT; i++) {
        auto e = launch(i%NUM_COPIES); e.wait();
        auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1-t0)/1000.0);
    }
    std::sort(times.begin(), times.end());
    double med = times[IT/2];
    double contract_bytes = (double)in_bytes + (double)qs_bytes + (double)sc_bytes
                           + (double)(d_elems*2) + (double)(d_elems*2) + (double)out_bytes;
    double bw = contract_bytes / (med*1e-6) / 1e9;
    const double DRAM_ROOFLINE_GBPS = 587.4;
    printf("Median: %.2f us  P10=%.2f  P90=%.2f\n", med, times[IT/10], times[IT*9/10]);
    printf("Contract bytes: %.2f MB\n", contract_bytes/1e6);
    printf("ESIMD_Q4K_SCALAR_RESULT median_us=%.3f bw_gbs=%.2f roofline_pct=%.2f roofline_floor_us=%.3f\n",
           med, bw, bw/DRAM_ROOFLINE_GBPS*100.0, contract_bytes/(DRAM_ROOFLINE_GBPS*1e9)*1e6);

    for (int c = 0; c < NUM_COPIES; c++) { sycl::free(d_p[c],q); sycl::free(dm_p[c],q); sycl::free(sc_p[c],q); sycl::free(qs_p[c],q); }
    sycl::free(in_d,q); sycl::free(out_d,q);
    return 0;
}
