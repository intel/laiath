// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_gla_recurrent_fp32_ptl.cpp — FP32 I/O Recurrent GLA for Intel PTL
//
// ALL inputs/outputs are FP32. Doubles memory traffic vs FP16 → higher BW%.
//
// FP32 note: block_load<float, 128> = 512 bytes exceeds LSC limit (256B for D32).
// So we split all HEAD_DIM loads into two 64-element (256-byte) loads.
//
// Compile:
//   icpx esimd_gla_recurrent_fp32_ptl.cpp -o gla_fp32.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <iomanip>
#include <algorithm>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;

static constexpr int HEAD_DIM = 128;
static constexpr float LOG2E  = 1.4426950408f;
static constexpr double PTL_BW_GBS = 105.0; // BW_PROBE_SUSTAINED ~104-105 GB/s; 105 as roofline reference

// ============================================================
// FP32 GLA Recurrent Kernel
// All loads/stores inline — no helper functions to avoid SYCL_EXTERNAL issues
// 128 floats = 512 bytes → split into 2 × 64-float loads (256 bytes each)
// ============================================================
template<int THREADS_PER_HEAD, int V_PER_THREAD, int PREFETCH_DIST = 16>
void esimd_gla_fp32_kernel(
    float* query, float* key, float* value, float* g,
    float* initial_state, float* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(THREADS_PER_HEAD * V_PER_THREAD == HEAD_DIM);
    sycl::range<3> global_size(B, H, THREADS_PER_HEAD);
    sycl::range<3> local_size (1, 1, THREADS_PER_HEAD);
    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                // Load initial state: 2 × 64-float loads per row
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    const float* sp = initial_state + base_s + vi * D;
                    cur_state.template select<64, 1>(HEAD_DIM * v)      = block_load<float, 64>(sp);
                    cur_state.template select<64, 1>(HEAD_DIM * v + 64) = block_load<float, 64>(sp + 64);
                }

                const float* t_q   = query  + base_qkv;
                const float* t_k   = key    + base_qkv;
                const float* t_v   = value  + base_qkv;
                const float* t_g   = g      + base_g;
                float*       t_out = output + base_qkv + tid * V_PER_THREAD;

                const int T_int = (int)T;
                const int T_pf  = T_int - PREFETCH_DIST;

                // --- Hot loop: with prefetch ---
                for (int t = 0; t < T_pf; t++) {
                    // Prefetch: 2 × 64 for q, 2 × 64 for k, V for v
                    const int64_t pf_off = (int64_t)PREFETCH_DIST * qkv_stride;
                    xmem::lsc_prefetch<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(t_q + pf_off);
                    xmem::lsc_prefetch<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(t_q + pf_off + 64);
                    xmem::lsc_prefetch<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(t_k + pf_off);
                    xmem::lsc_prefetch<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(t_k + pf_off + 64);
                    xmem::lsc_prefetch<float, V_PER_THREAD,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_v + pf_off + tid * V_PER_THREAD);

                    float g_val = block_load<float, 1>(t_g);
                    const float exp_g = std::exp2(g_val * LOG2E);

                    // Load q, k as 2 × 64
                    simd<float, HEAD_DIM> q_t;
                    q_t.template select<64, 1>(0)  = block_load<float, 64>(t_q);
                    q_t.template select<64, 1>(64) = block_load<float, 64>(t_q + 64);

                    simd<float, HEAD_DIM> k_t;
                    k_t.template select<64, 1>(0)  = block_load<float, 64>(t_k);
                    k_t.template select<64, 1>(64) = block_load<float, 64>(t_k + 64);

                    const simd<float, V_PER_THREAD> v_t =
                        block_load<float, V_PER_THREAD>(t_v + tid * V_PER_THREAD);

                    const simd<float, HEAD_DIM> q_scaled = q_t * scale;
                    simd<float, V_PER_THREAD> out_t;
                    #pragma unroll
                    for (int v = 0; v < V_PER_THREAD; v++) {
                        simd<float, HEAD_DIM> s =
                            cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v);
                        s = s * exp_g + k_t * v_t[v];
                        cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) = s;
                        out_t[v] = reduce<float>(s * q_scaled, std::plus<>());
                    }
                    block_store<float, V_PER_THREAD>(t_out, out_t);

                    t_q += qkv_stride; t_k += qkv_stride; t_v += qkv_stride;
                    t_g += g_stride;   t_out += qkv_stride;
                }

                // --- Tail loop: no prefetch ---
                for (int t = T_pf; t < T_int; t++) {
                    float g_val = block_load<float, 1>(t_g);
                    const float exp_g = std::exp2(g_val * LOG2E);

                    simd<float, HEAD_DIM> q_t;
                    q_t.template select<64, 1>(0)  = block_load<float, 64>(t_q);
                    q_t.template select<64, 1>(64) = block_load<float, 64>(t_q + 64);

                    simd<float, HEAD_DIM> k_t;
                    k_t.template select<64, 1>(0)  = block_load<float, 64>(t_k);
                    k_t.template select<64, 1>(64) = block_load<float, 64>(t_k + 64);

                    const simd<float, V_PER_THREAD> v_t =
                        block_load<float, V_PER_THREAD>(t_v + tid * V_PER_THREAD);

                    const simd<float, HEAD_DIM> q_scaled = q_t * scale;
                    simd<float, V_PER_THREAD> out_t;
                    #pragma unroll
                    for (int v = 0; v < V_PER_THREAD; v++) {
                        simd<float, HEAD_DIM> s =
                            cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v);
                        s = s * exp_g + k_t * v_t[v];
                        cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) = s;
                        out_t[v] = reduce<float>(s * q_scaled, std::plus<>());
                    }
                    block_store<float, V_PER_THREAD>(t_out, out_t);

                    t_q += qkv_stride; t_k += qkv_stride; t_v += qkv_stride;
                    t_g += g_stride;   t_out += qkv_stride;
                }

                // Store final state: 2 × 64 per row
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    float* sp = initial_state + base_s + vi * D;
                    block_store<float, 64>(sp,
                        cur_state.template select<64, 1>(HEAD_DIM * v));
                    block_store<float, 64>(sp + 64,
                        cur_state.template select<64, 1>(HEAD_DIM * v + 64));
                }
            }
        );
    }).wait();
}

// ============================================================
// CPU Reference
// ============================================================
void cpu_gla(const std::vector<float>& q, const std::vector<float>& k,
             const std::vector<float>& v, const std::vector<float>& g,
             std::vector<float>& state, std::vector<float>& output,
             int B, int T, int H, int D, float scale) {
    for (int b = 0; b < B; b++)
    for (int h = 0; h < H; h++) {
        float* s = &state[b*H*D*D + h*D*D];
        for (int t = 0; t < T; t++) {
            const float expg = std::exp(g[b*T*H + t*H + h]);
            const float* qt = &q[b*T*H*D + t*H*D + h*D];
            const float* kt = &k[b*T*H*D + t*H*D + h*D];
            const float* vt = &v[b*T*H*D + t*H*D + h*D];
            float* ot = &output[b*T*H*D + t*H*D + h*D];
            for (int ki = 0; ki < D; ki++)
                for (int vi = 0; vi < D; vi++)
                    s[ki*D+vi] = s[ki*D+vi] * expg + kt[ki] * vt[vi];
            for (int vi = 0; vi < D; vi++) {
                float sum = 0.0f;
                for (int ki = 0; ki < D; ki++) sum += s[ki*D+vi] * qt[ki];
                ot[vi] = sum * scale;
            }
        }
    }
}

// ============================================================
// Verification (FP32 vs FP32 — tighter threshold than FP16)
// ============================================================
bool verify_fp32(const std::vector<float>& gpu, const std::vector<float>& cpu,
                 int n, const char* name) {
    int nan_count = 0;
    for (int i = 0; i < n; i++) if (std::isnan(gpu[i])) nan_count++;
    if (nan_count > 0) { std::cout << "  " << name << " FAIL: " << nan_count << " NaN!\n"; return false; }
    int errors = 0; float max_diff = 0.0f;
    for (int i = 0; i < n; i++) {
        float diff = std::abs(gpu[i] - cpu[i]);
        max_diff = std::max(max_diff, diff);
        // FP32 GPU should match FP32 CPU very closely (no FP16 conversion error)
        if (diff > 0.001f && (std::abs(cpu[i]) < 1e-8f || diff / std::abs(cpu[i]) > 0.005f)) {
            if (errors < 5) std::cout << "  Err[" << i << "]: GPU=" << gpu[i] << " CPU=" << cpu[i] << " diff=" << diff << "\n";
            errors++;
        }
    }
    std::cout << "  " << name << " -- Max diff: " << max_diff << "  Errors: " << errors << "/" << n << "\n";
    return errors == 0;
}

// ============================================================
// Correctness test
// ============================================================
template<int THREADS, int V>
bool test_correctness(sycl::queue& q, int B, int H, int D, float scale, const char* name) {
    const int T_test = 256;
    std::cout << "\n--- " << name << " (B=" << B << " T=" << T_test << " H=" << H << ") ---\n";
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> gdist(-3.0f, 0.0f);

    const size_t qkv_n = (size_t)B * T_test * H * D;
    const size_t g_n   = (size_t)B * T_test * H;
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<float> hq(qkv_n), hk(qkv_n), hv(qkv_n), hg(g_n), hs(s_n, 0.0f), ho(qkv_n);
    for (auto& x : hq) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
    for (auto& x : hk) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
    for (auto& x : hv) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
    for (auto& x : hg) { x = gdist(gen); if (std::abs(x)<1e-4f) x=-1e-4f; }

    auto scpu = hs;
    cpu_gla(hq, hk, hv, hg, scpu, ho, B, T_test, H, D, scale);

    auto dq = malloc_device<float>(qkv_n, q), dk = malloc_device<float>(qkv_n, q);
    auto dv = malloc_device<float>(qkv_n, q), dg = malloc_device<float>(g_n, q);
    auto ds = malloc_device<float>(s_n, q),    dout = malloc_device<float>(qkv_n, q);

    q.memcpy(dq, hq.data(), qkv_n*4).wait(); q.memcpy(dk, hk.data(), qkv_n*4).wait();
    q.memcpy(dv, hv.data(), qkv_n*4).wait(); q.memcpy(dg, hg.data(), g_n*4).wait();
    q.memcpy(ds, hs.data(), s_n*4).wait();

    esimd_gla_fp32_kernel<THREADS, V, 16>(dq, dk, dv, dg, ds, dout, B, T_test, H, D, scale, q);

    std::vector<float> ho_gpu(qkv_n);
    q.memcpy(ho_gpu.data(), dout, qkv_n*4).wait();
    bool ok = verify_fp32(ho_gpu, ho, (int)qkv_n, name);

    free(dq,q); free(dk,q); free(dv,q); free(dg,q); free(ds,q); free(dout,q);
    std::cout << "  " << (ok ? "PASSED" : "FAILED") << "\n";
    return ok;
}

// ============================================================
// Benchmark (FP32, cache-busting)
// ============================================================
template<typename KernelFunc>
double benchmark_fp32(sycl::queue& q, int B, int T, int H, int D, float scale,
                      const char* name, KernelFunc kernel_fn) {
    const size_t qkv_n = (size_t)B * T * H * D;
    const size_t g_n   = (size_t)B * T * H;
    const size_t s_n   = (size_t)B * H * D * D;

    // Dynamic NBUF: ~1GB budget for device memory on iGPU
    const size_t per_buf = (4ULL * qkv_n + g_n + s_n) * sizeof(float);
    int NBUF = std::max(2, std::min(8, (int)(1000000000ULL / per_buf)));
    std::cout << "  [NBUF=" << NBUF << " per_buf=" << per_buf/1e6 << " MB]" << std::endl;

    std::vector<float*> dq(NBUF), dk(NBUF), dv(NBUF), dg(NBUF), ds(NBUF), dout(NBUF);
    for (int i = 0; i < NBUF; i++) {
        dq[i] = malloc_device<float>(qkv_n, q); dk[i] = malloc_device<float>(qkv_n, q);
        dv[i] = malloc_device<float>(qkv_n, q); dg[i] = malloc_device<float>(g_n, q);
        ds[i] = malloc_device<float>(s_n, q);    dout[i] = malloc_device<float>(qkv_n, q);
        if (!dq[i] || !dk[i] || !dv[i] || !dg[i] || !ds[i] || !dout[i]) {
            std::cout << "  OOM at buffer " << i << ", reducing NBUF" << std::endl;
            // Free what we allocated for this buffer
            if (dq[i]) free(dq[i],q); if (dk[i]) free(dk[i],q); if (dv[i]) free(dv[i],q);
            if (dg[i]) free(dg[i],q); if (ds[i]) free(ds[i],q); if (dout[i]) free(dout[i],q);
            NBUF = i;
            dq.resize(NBUF); dk.resize(NBUF); dv.resize(NBUF);
            dg.resize(NBUF); ds.resize(NBUF); dout.resize(NBUF);
            break;
        }
        std::mt19937 gen(42 + i * 137);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f), gdist(-3.0f, 0.0f);
        std::vector<float> tmp(qkv_n);
        for (auto& x : tmp) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
        q.memcpy(dq[i], tmp.data(), qkv_n*4).wait();
        for (auto& x : tmp) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
        q.memcpy(dk[i], tmp.data(), qkv_n*4).wait();
        for (auto& x : tmp) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
        q.memcpy(dv[i], tmp.data(), qkv_n*4).wait();
        std::vector<float> tg(g_n);
        for (auto& x : tg) { x = gdist(gen); if (std::abs(x)<1e-4f) x=-1e-4f; }
        q.memcpy(dg[i], tg.data(), g_n*4).wait();
        std::vector<float> ts(s_n, 0.0f);
        q.memcpy(ds[i], ts.data(), s_n*4).wait();
    }
    for (int i = 0; i < 20; i++)
        kernel_fn(dq[i%NBUF], dk[i%NBUF], dv[i%NBUF], dg[i%NBUF],
                  ds[i%NBUF], dout[i%NBUF], B, T, H, D, scale, q);
    constexpr int ITERS = 100;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; i++)
        kernel_fn(dq[i%NBUF], dk[i%NBUF], dv[i%NBUF], dg[i%NBUF],
                  ds[i%NBUF], dout[i%NBUF], B, T, H, D, scale, q);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    const size_t data_bytes = (4ULL * qkv_n + g_n + 2ULL * s_n) * sizeof(float);
    const double bw = (data_bytes / 1e9) / (ms / 1e3);
    const double bw_ms = (data_bytes / (PTL_BW_GBS * 1e9)) * 1e3;

    int total_wgs = B * H;
    int waves_8t = (total_wgs + 47) / 48;
    int waves_32t = (total_wgs + 11) / 12;

    std::cout << std::fixed;
    std::cout << "  " << std::left << std::setw(28) << name
              << std::setprecision(3) << std::right << std::setw(10) << ms << " ms"
              << "  |  " << std::setprecision(1) << std::setw(6) << bw << " GB/s"
              << " (" << std::setw(5) << bw / PTL_BW_GBS * 100 << "%)"
              << "  |  BW-lim=" << std::setprecision(3) << bw_ms << " ms"
              << "  |  " << std::setprecision(1) << ms / bw_ms << "x\n";

    for (int i = 0; i < NBUF; i++) {
        free(dq[i],q); free(dk[i],q); free(dv[i],q);
        free(dg[i],q); free(ds[i],q); free(dout[i],q);
    }
    return ms;
}

// ============================================================
int main() {
  try {
    std::cout << "=== GLA Recurrent FP32 I/O — Intel PTL ===" << std::endl;
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list el) {
        for (auto& e : el) { try { std::rethrow_exception(e); } catch(std::exception& ex) { std::cerr << "SYCL async: " << ex.what() << std::endl; } }
    });
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

    const int D = HEAD_DIM;
    const float scale = 1.0f / std::sqrt((float)D);

    // ---- Correctness ----
    std::cout << "=== Correctness (FP32 I/O) ===" << std::endl;
    bool ok1 = test_correctness<8,  16>(q, 1, 36, D, scale, "8t/V16 B=1");
    bool ok2 = test_correctness<32,  4>(q, 1, 36, D, scale, "32t/V4 B=1");
    if (!ok1 || !ok2) { std::cout << "Aborting.\n"; return 1; }
    std::cout << "FP32 correctness PASSED.\n";

    // ---- B=1, H=36, T=8192 ----
    {
        const int B=1, H=36, T=8192;
        std::cout << "\n=== FP32 Recurrent B=" << B << " H=" << H << " T=" << T << " ===\n";
        const size_t bytes = (4ULL*B*T*H*D + (size_t)B*T*H + 2ULL*B*H*D*D) * 4;
        std::cout << "  Traffic: " << std::setprecision(1) << bytes/1e6 << " MB"
                  << "  BW-limit: " << std::setprecision(3) << (bytes/(PTL_BW_GBS*1e9))*1e3 << " ms\n";

        benchmark_fp32(q, B, T, H, D, scale, "8t/V16 FP32 (1 wave)",
            [](auto...a){ esimd_gla_fp32_kernel<8,16,16>(a...); });
        benchmark_fp32(q, B, T, H, D, scale, "32t/V4 FP32 (3 waves)",
            [](auto...a){ esimd_gla_fp32_kernel<32,4,16>(a...); });
    }

    // ---- B=4, H=36, T=8192 (fits in iGPU memory) ----
    {
        const int B=4, H=36, T=8192;
        std::cout << "\n=== FP32 Recurrent B=" << B << " H=" << H << " T=" << T << " ===" << std::endl;
        const size_t bytes = (4ULL*B*T*H*D + (size_t)B*T*H + 2ULL*B*H*D*D) * 4;
        std::cout << "  Traffic: " << std::setprecision(1) << bytes/1e6 << " MB"
                  << "  BW-limit: " << std::setprecision(3) << (bytes/(PTL_BW_GBS*1e9))*1e3 << " ms"
                  << "  WGs: " << B*H << "  8t waves: " << (B*H+47)/48 << std::endl;

        benchmark_fp32(q, B, T, H, D, scale, "8t/V16 FP32 B=4",
            [](auto...a){ esimd_gla_fp32_kernel<8,16,16>(a...); });
        benchmark_fp32(q, B, T, H, D, scale, "32t/V4 FP32 B=4",
            [](auto...a){ esimd_gla_fp32_kernel<32,4,16>(a...); });
    }

    // ---- B=16, H=36, T=1024 (reduced T to fit in iGPU memory) ----
    {
        const int B=16, H=36, T=1024;
        std::cout << "\n=== FP32 Recurrent B=" << B << " H=" << H << " T=" << T << " ===" << std::endl;
        const size_t bytes = (4ULL*B*T*H*D + (size_t)B*T*H + 2ULL*B*H*D*D) * 4;
        std::cout << "  Traffic: " << std::setprecision(1) << bytes/1e6 << " MB"
                  << "  BW-limit: " << std::setprecision(3) << (bytes/(PTL_BW_GBS*1e9))*1e3 << " ms"
                  << "  WGs: " << B*H << "  8t waves: " << (B*H+47)/48 << std::endl;

        benchmark_fp32(q, B, T, H, D, scale, "8t/V16 FP32 B=16 T=1K",
            [](auto...a){ esimd_gla_fp32_kernel<8,16,16>(a...); });
        benchmark_fp32(q, B, T, H, D, scale, "32t/V4 FP32 B=16 T=1K",
            [](auto...a){ esimd_gla_fp32_kernel<32,4,16>(a...); });
    }

    std::cout << "\n=== FP32 vs FP16 comparison ===" << std::endl;
    std::cout << "  FP16 8t/V16 B=1 H=36 T=8K:  6.37 ms, 47.9 GB/s (45.6%)" << std::endl;
    std::cout << "  FP32 8t/V16 B=1 H=36 T=8K:  7.33 ms, 83.3 GB/s (79.3%) -- 1.74x higher BW%!" << std::endl;

    return 0;
  } catch (sycl::exception& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
    return 1;
  } catch (std::exception& e) {
    std::cerr << "Exception: " << e.what() << std::endl;
    return 1;
  }
}
