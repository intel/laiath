// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Q6_K GEMV ESIMD kernel for Intel Xe2 (BMG)
// y[N] = dequant(W_q6k[N, K]) @ x[K]
//
// Split buffer layout:
//   ql:     [N, K/2]    uint8  — low 4 bits packed as nibbles
//   qh:     [N, K/4]    uint8  — upper 2 bits packed (4 elements per byte, 2 bits each)
//   scales: [N, K/32]   fp16   — per-sub-block scale (pre-computed)
//   mins:   [N, K/32]   fp16   — per-sub-block min   (pre-computed)
//   x:      [K]         fp16   — input activation
//   y:      [N]         fp16   — output
//
// Dequant: val6 = ql_nibble | (qh_2bit << 4),  range [0, 63]
//          weight = scales[j] * val6 - mins[j]
//
// Pre-shuffle qh (same technique as Q5_K v18):
//   Original: qh[j] bits [2p+1:2p] → element 4j+p     (stride-4 for fixed p)
//   Shuffled: field p from all 128 bytes → 128 CONTIGUOUS elements (stride-1)
//
// Bandwidth (N=K=4096):
//   ql:     N*K/2    =  8,388,608
//   qh:     N*K/4    =  4,194,304
//   scales: N*K/32*2 =  1,048,576
//   mins:   N*K/32*2 =  1,048,576
//   x:      K*2      =      8,192
//   y:      N*2      =      8,192
//   Total:             14,697,472 (~14.01 MB)
//   At 550 GB/s: 25.5 us theoretical minimum
//
// icpx q6k_gemv.cpp -o q6k_gemv.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"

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

// CPU pre-shuffle: rearrange qh so stride-4 → stride-1 for GPU
// For each 128-byte chunk (512 elements):
//   shuffled[j] field p = orig[32*p + j/4] field (j%4)
void preshuffle_qh6(const uint8_t* orig, uint8_t* shuf, int total_bytes) {
    for (int chunk = 0; chunk < total_bytes; chunk += 128) {
        for (int j = 0; j < 128; j++) {
            uint8_t result = 0;
            for (int p = 0; p < 4; p++) {
                int src_idx = 32*p + j/4;
                int src_field = j % 4;
                uint8_t val = (orig[chunk + src_idx] >> (2*src_field)) & 3;
                result |= val << (2*p);
            }
            shuf[chunk + j] = result;
        }
    }
}

template<int N_DIM, int K_DIM>
void q6k_gemv_kernel(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,     // pre-shuffled!
    const fp16*    __restrict__ scales,
    const fp16*    __restrict__ mins,
    const fp16*    __restrict__ x,
    fp16*          __restrict__ y,
    sycl::nd_item<1> ndi)
{
    const int row = ndi.get_group(0) * ROWS + ndi.get_local_id(0);
    if (row >= N_DIM) return;

    constexpr int VL_HALF = VL / 2;    // 256
    constexpr int VL_QTR  = VL / 4;    // 128
    constexpr int VL_GS   = VL / GS;   // 16
    constexpr int K_ITERS = K_DIM / VL;
    constexpr int QL_STRIDE = K_DIM / 2;
    constexpr int QH_STRIDE = K_DIM / 4;
    constexpr int SC_STRIDE = K_DIM / GS;

    simd<float, 8> acc(0.0f);
    int ai = 0;

    #pragma unroll
    for (int iter = 0; iter < K_ITERS; iter++) {
        const int k = iter * VL;

        simd<fp16, VL> act = block_load<fp16, VL>(x + k);
        simd<float, VL> act_f = act;

        simd<uint8_t, VL_HALF> ql_data = block_load<uint8_t, VL_HALF>(
            ql + (size_t)row * QL_STRIDE + k / 2);
        simd<uint8_t, VL_QTR> qh_data = block_load<uint8_t, VL_QTR>(
            qh + (size_t)row * QH_STRIDE + k / 4);

        simd<fp16, VL_GS> sc_h = block_load<fp16, VL_GS>(
            scales + (size_t)row * SC_STRIDE + k / GS);
        simd<fp16, VL_GS> mn_h = block_load<fp16, VL_GS>(
            mins + (size_t)row * SC_STRIDE + k / GS);
        simd<float, VL_GS> sc_f = sc_h;
        simd<float, VL_GS> mn_f = mn_h;

        // Unpack ql nibbles → VL float (stride-2 interleave)
        simd<float, VL> weight_f;
        #pragma unroll
        for (int c = 0; c < VL_HALF / 64; c++) {
            auto p = ql_data.template select<64, 1>(c * 64);
            simd<float, 64> lo = p & 0x0F;
            simd<float, 64> hi = (p >> 4) & 0x0F;
            weight_f.template select<64, 2>(c * 128)     = lo;
            weight_f.template select<64, 2>(c * 128 + 1) = hi;
        }

        // Add qh upper 2 bits — STRIDE-1 thanks to pre-shuffle!
        // field p from 128 shuffled bytes → 128 contiguous elements
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            simd<uint8_t, VL_QTR> ext = (qh_data >> (2*p)) & 3;
            simd<float, VL_QTR> ef = ext;
            weight_f.template select<VL_QTR, 1>(p * VL_QTR) += ef * 16.0f;
        }

        // Dequant: w = scale * val6 - min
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
    printf("N=%d K=%d VL=%d ROWS=%d (Q6_K GEMV, pre-shuffled qh)\n", N, K, VL, ROWS);

    size_t ql_b=N*K/2, qh_b=N*K/4, sc_n=N*K/GS;
    uint8_t** ql_p=new uint8_t*[NC]; uint8_t** qh_p=new uint8_t*[NC];
    fp16** sc_p=new fp16*[NC]; fp16** mn_p=new fp16*[NC];
    for(int c=0;c<NC;c++){
        ql_p[c]=(uint8_t*)malloc_device(ql_b,q);
        qh_p[c]=(uint8_t*)malloc_device(qh_b,q);
        sc_p[c]=(fp16*)malloc_device(sc_n*2,q);
        mn_p[c]=(fp16*)malloc_device(sc_n*2,q);
    }
    fp16*x_d=(fp16*)malloc_device(K*2,q);fp16*y_d=(fp16*)malloc_device(N*2,q);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> db(0,255);
    std::uniform_real_distribution<float> df(0.001f,0.1f), da(-1.f,1.f);
    std::vector<uint8_t> ql_h(ql_b), qh_h(qh_b), qh_shuf(qh_b);
    std::vector<fp16> sc_h(sc_n), mn_h(sc_n), x_h(K), y_h(N);

    for(auto&v:ql_h)v=db(rng); for(auto&v:qh_h)v=db(rng);
    for(auto&v:sc_h)v=(fp16)df(rng); for(auto&v:mn_h)v=(fp16)df(rng);
    for(auto&v:x_h)v=(fp16)da(rng);
    q.memcpy(x_d,x_h.data(),K*2).wait();

    // Copy 0: save original qh for CPU reference
    for(auto&v:ql_h)v=db(rng); for(auto&v:qh_h)v=db(rng);
    std::vector<uint8_t> ql_orig0(ql_h), qh_orig0(qh_h);
    for(int n=0;n<N;n++)
        preshuffle_qh6(qh_h.data()+n*(K/4), qh_shuf.data()+n*(K/4), K/4);
    q.memcpy(ql_p[0],ql_h.data(),ql_b);
    q.memcpy(qh_p[0],qh_shuf.data(),qh_b);
    q.memcpy(sc_p[0],sc_h.data(),sc_n*2);
    q.memcpy(mn_p[0],mn_h.data(),sc_n*2);

    for(int c=1;c<NC;c++){
        for(auto&v:ql_h)v=db(rng); for(auto&v:qh_h)v=db(rng);
        for(int n=0;n<N;n++)
            preshuffle_qh6(qh_h.data()+n*(K/4), qh_shuf.data()+n*(K/4), K/4);
        q.memcpy(ql_p[c],ql_h.data(),ql_b);
        q.memcpy(qh_p[c],qh_shuf.data(),qh_b);
        q.memcpy(sc_p[c],sc_h.data(),sc_n*2);
        q.memcpy(mn_p[c],mn_h.data(),sc_n*2);
    }
    q.wait();

    // CPU reference (original qh, copy 0)
    ql_h = ql_orig0; qh_h = qh_orig0;
    std::vector<float> yr(N,0);
    for(int n=0;n<N;n++){float a=0; for(int k=0;k<K;k++){
        uint8_t pk=ql_h[n*(K/2)+k/2];
        uint8_t lo4=(k%2==0)?(pk&0xF):((pk>>4)&0xF);
        uint8_t hi2=(qh_h[n*(K/4)+k/4]>>((k%4)*2))&3;
        float v=(float)(lo4|(hi2<<4)); int sb=k/GS;
        a+=((float)sc_h[n*(K/GS)+sb]*v-(float)mn_h[n*(K/GS)+sb])*(float)x_h[k];}yr[n]=a;}

    constexpr int NWG=N/ROWS;
    auto launch=[&](const uint8_t*a,const uint8_t*b,const fp16*c,const fp16*d){
        return q.submit([&](handler&cgh){cgh.parallel_for(nd_range<1>(NWG*ROWS,ROWS),
            [=](nd_item<1>ndi)SYCL_ESIMD_KERNEL{
                q6k_gemv_kernel<N,K>(a,b,c,d,x_d,y_d,ndi);});});};

    launch(ql_p[0],qh_p[0],sc_p[0],mn_p[0]).wait();
    q.memcpy(y_h.data(),y_d,N*2).wait();
    int nc=0,fc=0;float ma=0,mr=0;
    for(int n=0;n<N;n++){float g=(float)y_h[n],r=yr[n];if(std::isnan(g)){nc++;continue;}
        float ad=std::abs(g-r),rd=std::abs(r)>1e-6f?ad/std::abs(r):ad;
        ma=std::max(ma,ad);mr=std::max(mr,rd);if(ad>1.f&&rd>0.05f)fc++;}
    printf("Correctness: NaN=%d fail=%d max_abs=%.4f max_rel=%.4f\n",nc,fc,ma,mr);
    if(nc>0||fc>0){printf("FAILED\n");return 1;}

    for(int i=0;i<WU;i++)launch(ql_p[i%NC],qh_p[i%NC],sc_p[i%NC],mn_p[i%NC]).wait();
    std::vector<double>times;
    for(int i=0;i<IT;i++){int c=i%NC;
        auto e=launch(ql_p[c],qh_p[c],sc_p[c],mn_p[c]);e.wait();
        auto t0=e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1=e.get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1-t0)/1000.0);}
    std::sort(times.begin(),times.end());
    double med=times[IT/2];
    double bytes=(double)N*K/2+(double)N*K/4+(double)N*(K/GS)*4+K*2.0+N*2.0;
    double bw=bytes/(med*1e-6)/1e9;
    printf("Median: %.1f us  (%.1f GB/s, %.1f%% of 550)\n",med,bw,bw/550*100);
    printf("P10: %.1f  P90: %.1f  Bytes: %.2f MB\n",times[IT/10],times[IT*9/10],bytes/1e6);

    for(int c=0;c<NC;c++){free(ql_p[c],q);free(qh_p[c],q);free(sc_p[c],q);free(mn_p[c],q);}
    free(x_d,q);free(y_d,q);delete[]ql_p;delete[]qh_p;delete[]sc_p;delete[]mn_p;
    return 0;
}
