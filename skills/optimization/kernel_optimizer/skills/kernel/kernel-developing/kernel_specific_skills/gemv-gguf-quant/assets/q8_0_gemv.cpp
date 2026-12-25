// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Q8_0 GEMV ESIMD kernel for Intel Xe2 (BMG)
// y[N] = dequant(W_q8[N, K]) @ x[K]
//
// Split buffer layout:
//   qs:     [N, K]      uint8  — 8-bit quantized weights (unsigned, range [0,255])
//   scales: [N, K/32]   fp16   — per-sub-block scale (pre-computed)
//   mins:   [N, K/32]   fp16   — per-sub-block min   (pre-computed)
//   x:      [K]         fp16   — input activation
//   y:      [N]         fp16   — output
//
// Dequant: weight = scales[j] * uint8_val - mins[j]
//
// No nibble unpacking, no bit extraction — just load uint8 and convert.
// This is the simplest and should hit near-perfect bandwidth.
//
// Bandwidth (N=K=4096):
//   qs:     N*K      = 16,777,216
//   scales: N*K/32*2 =  1,048,576
//   mins:   N*K/32*2 =  1,048,576
//   x:      K*2      =      8,192
//   y:      N*2      =      8,192
//   Total:             18,890,752 (~18.02 MB)
//   At 550 GB/s: 32.8 us theoretical minimum
//
// icpx q8_0_gemv.cpp -o q8_0_gemv.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace esimd_detail = sycl::ext::intel::esimd::detail;
using fp16 = sycl::half;

constexpr int VL   = 512;
constexpr int ROWS = 4;
constexpr int GS   = 32;

template<int N_DIM, int K_DIM>
void q8_0_gemv_kernel(
    const uint8_t* __restrict__ qs,
    const fp16*    __restrict__ scales,
    const fp16*    __restrict__ mins,
    const fp16*    __restrict__ x,
    fp16*          __restrict__ y,
    sycl::nd_item<1> ndi)
{
    const int row = ndi.get_group(0) * ROWS + ndi.get_local_id(0);
    if (row >= N_DIM) return;

    constexpr int VL_GS   = VL / GS;
    constexpr int K_ITERS = K_DIM / VL;
    constexpr int QS_STRIDE = K_DIM;
    constexpr int SC_STRIDE = K_DIM / GS;

    simd<float, 8> acc(0.0f);
    int ai = 0;

    #pragma unroll
    for (int iter = 0; iter < K_ITERS; iter++) {
        const int k = iter * VL;

        // Load activation
        simd<fp16, VL> act = block_load<fp16, VL>(x + k);
        simd<float, VL> act_f = act;

        // Load 512 uint8 weights (no unpacking needed!)
        // Load in 4 chunks of 128 to stay within block_load limits
        simd<float, VL> weight_f;
        #pragma unroll
        for (int c = 0; c < VL / 128; c++) {
            simd<uint8_t, 128> raw = block_load<uint8_t, 128>(
                qs + (size_t)row * QS_STRIDE + k + c * 128);
            simd<float, 128> wf = raw;
            weight_f.template select<128, 1>(c * 128) = wf;
        }

        // Load scales and mins
        simd<fp16, VL_GS> sc_h = block_load<fp16, VL_GS>(
            scales + (size_t)row * SC_STRIDE + k / GS);
        simd<fp16, VL_GS> mn_h = block_load<fp16, VL_GS>(
            mins + (size_t)row * SC_STRIDE + k / GS);
        simd<float, VL_GS> sc_f = sc_h;
        simd<float, VL_GS> mn_f = mn_h;

        // Dequant: w = scale * val8 - min
        #pragma unroll
        for (int sb = 0; sb < VL_GS; sb++) {
            float s = sc_f[sb];
            float m = mn_f[sb];
            weight_f.template select<32, 1>(sb * 32) =
                weight_f.template select<32, 1>(sb * 32) * s - m;
        }

        // Dot product
        simd<float, VL> prod = weight_f * act_f;
        float dot = esimd_detail::sum<float, float, VL>(prod);
        acc[ai] += dot;
        ai = (ai + 1) & 7;
    }

    y[row] = (fp16)esimd_detail::sum<float, float, 8>(acc);
}

int main() {
    constexpr int N=4096, K=4096, NC=32, WU=20, IT=3000;
    queue q(gpu_selector_v, property::queue::enable_profiling{});
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    printf("N=%d K=%d VL=%d ROWS=%d (Q8_0 GEMV)\n", N, K, VL, ROWS);

    size_t qs_b = (size_t)N*K, sc_n = N*K/GS;
    uint8_t** qs_p = new uint8_t*[NC];
    fp16** sc_p = new fp16*[NC];
    fp16** mn_p = new fp16*[NC];
    for(int c=0; c<NC; c++) {
        qs_p[c] = (uint8_t*)malloc_device(qs_b, q);
        sc_p[c] = (fp16*)malloc_device(sc_n*2, q);
        mn_p[c] = (fp16*)malloc_device(sc_n*2, q);
    }
    fp16* x_d = (fp16*)malloc_device(K*2, q);
    fp16* y_d = (fp16*)malloc_device(N*2, q);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> db(0, 255);
    std::uniform_real_distribution<float> df(0.001f, 0.1f), da(-1.f, 1.f);
    std::vector<uint8_t> qs_h(qs_b);
    std::vector<fp16> sc_h(sc_n), mn_h(sc_n), x_h(K), y_h(N);

    for(auto& v : qs_h) v = db(rng);
    for(auto& v : sc_h) v = (fp16)df(rng);
    for(auto& v : mn_h) v = (fp16)df(rng);
    for(auto& v : x_h) v = (fp16)da(rng);
    q.memcpy(x_d, x_h.data(), K*2).wait();

    for(int c=0; c<NC; c++) {
        for(auto& v : qs_h) v = db(rng);
        q.memcpy(qs_p[c], qs_h.data(), qs_b);
        q.memcpy(sc_p[c], sc_h.data(), sc_n*2);
        q.memcpy(mn_p[c], mn_h.data(), sc_n*2);
    }
    q.wait();

    // CPU reference (copy 0)
    q.memcpy(qs_h.data(), qs_p[0], qs_b).wait();
    q.memcpy(sc_h.data(), sc_p[0], sc_n*2).wait();
    q.memcpy(mn_h.data(), mn_p[0], sc_n*2).wait();

    std::vector<float> yr(N, 0);
    for(int n=0; n<N; n++) {
        float a = 0;
        for(int k=0; k<K; k++) {
            float v = (float)qs_h[n*K + k];
            int sb = k / GS;
            a += ((float)sc_h[n*(K/GS)+sb] * v - (float)mn_h[n*(K/GS)+sb]) * (float)x_h[k];
        }
        yr[n] = a;
    }

    constexpr int NWG = N/ROWS;
    auto launch = [&](const uint8_t* a, const fp16* c, const fp16* d) {
        return q.submit([&](handler& cgh) {
            cgh.parallel_for(nd_range<1>(NWG*ROWS, ROWS),
                [=](nd_item<1> ndi) SYCL_ESIMD_KERNEL {
                    q8_0_gemv_kernel<N,K>(a, c, d, x_d, y_d, ndi);
                });
        });
    };

    launch(qs_p[0], sc_p[0], mn_p[0]).wait();
    q.memcpy(y_h.data(), y_d, N*2).wait();

    int nc=0, fc=0; float ma=0, mr=0;
    for(int n=0; n<N; n++) {
        float g = (float)y_h[n], r = yr[n];
        if(std::isnan(g)) { nc++; continue; }
        float ad = std::abs(g-r), rd = std::abs(r)>1e-6f ? ad/std::abs(r) : ad;
        ma = std::max(ma, ad); mr = std::max(mr, rd);
        if(ad > 1.f && rd > 0.05f) fc++;
    }
    printf("Correctness: NaN=%d fail=%d max_abs=%.4f max_rel=%.4f\n", nc, fc, ma, mr);
    if(nc > 0 || fc > 0) return 1;

    for(int i=0; i<WU; i++)
        launch(qs_p[i%NC], sc_p[i%NC], mn_p[i%NC]).wait();

    std::vector<double> times;
    for(int i=0; i<IT; i++) {
        int c = i % NC;
        auto e = launch(qs_p[c], sc_p[c], mn_p[c]);
        e.wait();
        auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1-t0)/1000.0);
    }
    std::sort(times.begin(), times.end());
    double med = times[IT/2];
    double bytes = (double)N*K + (double)N*(K/GS)*4 + K*2.0 + N*2.0;
    double bw = bytes / (med*1e-6) / 1e9;
    printf("Median: %.1f us  (%.1f GB/s, %.1f%% of 550)\n", med, bw, bw/550*100);
    printf("P10: %.1f  P90: %.1f  Bytes: %.2f MB\n", times[IT/10], times[IT*9/10], bytes/1e6);

    for(int c=0; c<NC; c++) { free(qs_p[c],q); free(sc_p[c],q); free(mn_p[c],q); }
    free(x_d, q); free(y_d, q);
    delete[] qs_p; delete[] sc_p; delete[] mn_p;
    return 0;
}
