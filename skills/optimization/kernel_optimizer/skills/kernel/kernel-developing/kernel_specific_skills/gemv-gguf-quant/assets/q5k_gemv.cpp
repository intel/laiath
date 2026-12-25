// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Q5_K GEMV v18 — pre-shuffled qh (bit-transpose), stride-8 → stride-1
//
// Pre-shuffle the qh buffer on CPU (same 64 bytes, zero memory increase).
// The bit-transpose rearranges so that extracting bit b from all 64 bytes
// gives the high bits for 64 CONTIGUOUS elements (positions 64b..64b+63).
//
// Original:  qh[j] bit b → element 8j+b     (stride-8 when b is fixed)
// Shuffled:  qh[j] bit b → element 64b+j    (stride-1 when b is fixed!)
//
// GPU kernel change: weight_f.select<64, 8>(bit) → weight_f.select<64, 1>(bit*64)
// Turns the most expensive operation (stride-8 scatter on 32 GRF) into
// the cheapest (stride-1 contiguous write into 4 GRF).
//
// icpx q5k_gemv_v18.cpp -o q5k_gemv_v18.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"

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

// CPU pre-shuffle: bit-transpose qh in groups of 8 bytes at stride 8
// For each 64-byte chunk (covering 512 elements):
//   shuffled[8g+p] bit b = original[8b+g] bit p
// Same 64 bytes, just rearranged.
void preshuffle_qh(const uint8_t* orig, uint8_t* shuffled, int total_bytes) {
    // Process in 64-byte chunks (each covering 512 elements)
    for (int chunk = 0; chunk < total_bytes; chunk += 64) {
        for (int g = 0; g < 8; g++) {
            for (int p = 0; p < 8; p++) {
                uint8_t result = 0;
                for (int b = 0; b < 8; b++) {
                    // bit b of shuffled[8g+p] = bit p of original[8b+g]
                    result |= ((orig[chunk + 8*b + g] >> p) & 1) << b;
                }
                shuffled[chunk + 8*g + p] = result;
            }
        }
    }
}

template<int N_DIM, int K_DIM>
void q5k_gemv_v18_kernel(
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

    constexpr int VL_HALF = VL / 2;
    constexpr int VL_8TH  = VL / 8;
    constexpr int VL_GS   = VL / GS;
    constexpr int K_ITERS = K_DIM / VL;
    constexpr int QL_STRIDE = K_DIM / 2;
    constexpr int QH_STRIDE = K_DIM / 8;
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
        simd<uint8_t, VL_8TH> qh_data = block_load<uint8_t, VL_8TH>(
            qh + (size_t)row * QH_STRIDE + k / 8);
        simd<fp16, VL_GS> sc_h = block_load<fp16, VL_GS>(
            scales + (size_t)row * SC_STRIDE + k / GS);
        simd<fp16, VL_GS> mn_h = block_load<fp16, VL_GS>(
            mins + (size_t)row * SC_STRIDE + k / GS);
        simd<float, VL_GS> sc_f = sc_h;
        simd<float, VL_GS> mn_f = mn_h;

        // Build weight vector (same ql unpack as v1)
        simd<float, VL> weight_f;
        #pragma unroll
        for (int c = 0; c < VL_HALF / 64; c++) {
            auto p = ql_data.template select<64, 1>(c * 64);
            simd<float, 64> lo = p & 0x0F;
            simd<float, 64> hi = (p >> 4) & 0x0F;
            weight_f.template select<64, 2>(c * 128)     = lo;
            weight_f.template select<64, 2>(c * 128 + 1) = hi;
        }

        // Add qh high bits — STRIDE-1 thanks to pre-shuffle!
        // bit b from shuffled qh[j] → element 64b + j → weight_f[64b + j]
        #pragma unroll
        for (int bit = 0; bit < 8; bit++) {
            simd<uint8_t, VL_8TH> ext = (qh_data >> bit) & 1;
            simd<float, VL_8TH> ef = ext;
            weight_f.template select<VL_8TH, 1>(bit * VL_8TH) += ef * 16.0f;
        }

        // Dequant (same as v1)
        #pragma unroll
        for (int sb = 0; sb < VL_GS; sb++) {
            float s = sc_f[sb];
            float m = mn_f[sb];
            weight_f.template select<32, 1>(sb * 32) =
                weight_f.template select<32, 1>(sb * 32) * s - m;
        }

        // Dot product (same as v1)
        simd<float, VL> prod = weight_f * act_f;
        float dot = esimd_detail::sum<float, float, VL>(prod);
        acc[ai] += dot;
        ai = (ai + 1) & 7;
    }

    y[row] = (fp16)esimd_detail::sum<float, float, 8>(acc);
}

int main() {
    constexpr int N=4096,K=4096,NC=32,WU=20,IT=3000;
    queue q(gpu_selector_v,property::queue::enable_profiling{});
    printf("Device: %s\n",q.get_device().get_info<sycl::info::device::name>().c_str());
    printf("N=%d K=%d VL=%d ROWS=%d (v18: pre-shuffled qh, stride-1)\n",N,K,VL,ROWS);

    size_t ql_b=N*K/2,qh_b=N*K/8,sc_n=N*K/GS;
    uint8_t**ql_p=new uint8_t*[NC];uint8_t**qh_p=new uint8_t*[NC];
    fp16**sc_p=new fp16*[NC];fp16**mn_p=new fp16*[NC];
    for(int c=0;c<NC;c++){ql_p[c]=(uint8_t*)malloc_device(ql_b,q);
        qh_p[c]=(uint8_t*)malloc_device(qh_b,q);
        sc_p[c]=(fp16*)malloc_device(sc_n*2,q);mn_p[c]=(fp16*)malloc_device(sc_n*2,q);}
    fp16*x_d=(fp16*)malloc_device(K*2,q);fp16*y_d=(fp16*)malloc_device(N*2,q);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int>db(0,255);
    std::uniform_real_distribution<float>df(0.001f,0.1f),da(-1.f,1.f);
    std::vector<uint8_t>ql_h(ql_b),qh_h(qh_b),qh_shuf(qh_b);
    std::vector<fp16>sc_h(sc_n),mn_h(sc_n),x_h(K),y_h(N);
    for(auto&v:ql_h)v=db(rng);for(auto&v:qh_h)v=db(rng);
    for(auto&v:sc_h)v=(fp16)df(rng);for(auto&v:mn_h)v=(fp16)df(rng);
    for(auto&v:x_h)v=(fp16)da(rng);
    q.memcpy(x_d,x_h.data(),K*2).wait();

    // Generate and upload copy 0 first (save original qh for CPU ref)
    for(auto&v:ql_h)v=db(rng);for(auto&v:qh_h)v=db(rng);
    std::vector<uint8_t> qh_orig0(qh_h);  // save original qh for copy 0
    std::vector<uint8_t> ql_orig0(ql_h);   // save original ql for copy 0
    for(int n=0;n<N;n++)
        preshuffle_qh(qh_h.data() + n*(K/8), qh_shuf.data() + n*(K/8), K/8);
    q.memcpy(ql_p[0],ql_h.data(),ql_b);
    q.memcpy(qh_p[0],qh_shuf.data(),qh_b);
    q.memcpy(sc_p[0],sc_h.data(),sc_n*2);
    q.memcpy(mn_p[0],mn_h.data(),sc_n*2);

    for(int c=1;c<NC;c++){
        for(auto&v:ql_h)v=db(rng);for(auto&v:qh_h)v=db(rng);
        for(int n=0;n<N;n++)
            preshuffle_qh(qh_h.data() + n*(K/8), qh_shuf.data() + n*(K/8), K/8);
        q.memcpy(ql_p[c],ql_h.data(),ql_b);
        q.memcpy(qh_p[c],qh_shuf.data(),qh_b);
        q.memcpy(sc_p[c],sc_h.data(),sc_n*2);
        q.memcpy(mn_p[c],mn_h.data(),sc_n*2);
    }
    q.wait();

    // CPU reference: use copy 0's ORIGINAL (non-shuffled) data
    ql_h = ql_orig0;
    qh_h = qh_orig0;

    // CPU reference (original qh layout)
    std::vector<float>yr(N,0);
    for(int n=0;n<N;n++){float a=0;for(int k=0;k<K;k++){
        uint8_t pk=ql_h[n*(K/2)+k/2];uint8_t lo=(k%2==0)?(pk&0xF):((pk>>4)&0xF);
        uint8_t hi=(qh_h[n*(K/8)+k/8]>>(k%8))&1;float v=(float)(lo|(hi<<4));int sb=k/GS;
        a+=((float)sc_h[n*(K/GS)+sb]*v-(float)mn_h[n*(K/GS)+sb])*(float)x_h[k];}yr[n]=a;}

    constexpr int NWG=N/ROWS;
    auto launch=[&](const uint8_t*a,const uint8_t*b,const fp16*c,const fp16*d){
        return q.submit([&](handler&cgh){cgh.parallel_for(nd_range<1>(NWG*ROWS,ROWS),
            [=](nd_item<1>ndi)SYCL_ESIMD_KERNEL{
                q5k_gemv_v18_kernel<N,K>(a,b,c,d,x_d,y_d,ndi);});});};

    launch(ql_p[0],qh_p[0],sc_p[0],mn_p[0]).wait();
    q.memcpy(y_h.data(),y_d,N*2).wait();
    int nc=0,fc=0;float ma=0,mr=0;
    for(int n=0;n<N;n++){float g=(float)y_h[n],r=yr[n];if(std::isnan(g)){nc++;continue;}
        float ad=std::abs(g-r),rd=std::abs(r)>1e-6f?ad/std::abs(r):ad;
        ma=std::max(ma,ad);mr=std::max(mr,rd);if(ad>1.f&&rd>0.05f)fc++;}
    printf("Correctness: NaN=%d fail=%d max_abs=%.4f max_rel=%.4f\n",nc,fc,ma,mr);
    if(nc>0||fc>0){printf("CORRECTNESS FAILED\n");return 1;}

    for(int i=0;i<WU;i++)launch(ql_p[i%NC],qh_p[i%NC],sc_p[i%NC],mn_p[i%NC]).wait();
    std::vector<double>times;
    for(int i=0;i<IT;i++){int c=i%NC;
        auto e=launch(ql_p[c],qh_p[c],sc_p[c],mn_p[c]);e.wait();
        auto t0=e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1=e.get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1-t0)/1000.0);}
    std::sort(times.begin(),times.end());
    double med=times[IT/2];
    double bytes=(double)N*K/2+(double)N*K/8+(double)N*(K/GS)*4+K*2.0+N*2.0;
    double bw=bytes/(med*1e-6)/1e9;
    printf("Median: %.1f us  (%.1f GB/s, %.1f%% of 550)\n",med,bw,bw/550*100);
    printf("P10: %.1f  P90: %.1f  Bytes: %.2f MB\n",times[IT/10],times[IT*9/10],bytes/1e6);

    for(int c=0;c<NC;c++){free(ql_p[c],q);free(qh_p[c],q);free(sc_p[c],q);free(mn_p[c],q);}
    free(x_d,q);free(y_d,q);delete[]ql_p;delete[]qh_p;delete[]sc_p;delete[]mn_p;
    return 0;
}
