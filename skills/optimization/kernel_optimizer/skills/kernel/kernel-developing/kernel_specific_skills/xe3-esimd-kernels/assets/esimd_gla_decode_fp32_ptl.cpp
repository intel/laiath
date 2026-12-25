// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_gla_decode_fp32_ptl.cpp — GLA Decode Kernel (T=1) for Intel PTL
//
// Decode: single timestep. Purely memory-bound (read state, compute one step, write state).
// No serial dependency across steps — all WGs independent.
//
// Traffic dominated by state: [B, H, D, D] float = B × H × 128 × 128 × 4 bytes
// State read+write = 2 × B × H × D × D × 4 bytes
//
// Roofline (FP32, H=32, D=128):
//   B=1:  state=4.2 MB → BW limit=37.5 μs (launch-overhead bound, ~5-10 μs fixed)
//   B=16: state=67 MB  → BW limit=0.60 ms (should be BW-bound)
//
// Key optimization: split-phase read-all → compute-all → write-all
// Use streaming L1 for state (bypass L1), cached for shared q/k
//
// Compile:
//   icpx esimd_gla_decode_fp32_ptl.cpp -o gla_decode.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF"
//
// Run:
//   powershell.exe -Command "& './gla_decode.exe'"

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
// GLA Decode Kernel — split-phase, FP32 I/O
//
// Phase 1: Prefetch + Load all state rows (streaming L1)
// Phase 2: Load token data (q, k, v, g) — cached
// Phase 3: Compute state update + dot product
// Phase 4: Store state (streaming L1) + output
// ============================================================
template<int THREADS_PER_HEAD, int V_PER_THREAD>
void esimd_gla_decode_kernel(
    float* query, float* key, float* value, float* g,
    float* state, float* output,
    int64_t B, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(THREADS_PER_HEAD * V_PER_THREAD == HEAD_DIM);
    // T=1 decode: one WG per (batch, head)
    sycl::range<3> global_size(B, H, THREADS_PER_HEAD);
    sycl::range<3> local_size (1, 1, THREADS_PER_HEAD);
    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                const int64_t qkv_base = (int64_t)b * H * D + (int64_t)h * D;
                const int64_t g_base   = (int64_t)b * H + h;
                const int64_t s_base   = (int64_t)b * H * D * D + (int64_t)h * D * D;

                simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                // ---- Phase 1: Load all state rows (streaming L1, cached L2) ----
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    // Split 128 floats into 2 × 64 loads (max 256 bytes per block_load)
                    cur_state.template select<64, 1>(HEAD_DIM * v) =
                        xmem::lsc_block_load<float, 64,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::streaming, xmem::cache_hint::cached>(
                            state + s_base + vi * D);
                    cur_state.template select<64, 1>(HEAD_DIM * v + 64) =
                        xmem::lsc_block_load<float, 64,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::streaming, xmem::cache_hint::cached>(
                            state + s_base + vi * D + 64);
                }

                // ---- Phase 2: Load token data (cached, shared across threads) ----
                simd<float, HEAD_DIM> q_t;
                q_t.template select<64, 1>(0) =
                    xmem::lsc_block_load<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        query + qkv_base);
                q_t.template select<64, 1>(64) =
                    xmem::lsc_block_load<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        query + qkv_base + 64);

                simd<float, HEAD_DIM> k_t;
                k_t.template select<64, 1>(0) =
                    xmem::lsc_block_load<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        key + qkv_base);
                k_t.template select<64, 1>(64) =
                    xmem::lsc_block_load<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        key + qkv_base + 64);

                const simd<float, V_PER_THREAD> v_t =
                    block_load<float, V_PER_THREAD>(value + qkv_base + tid * V_PER_THREAD);

                const float g_val = block_load<float, 1>(g + g_base);
                const float exp_g = std::exp2(g_val * LOG2E);

                // ---- Phase 3: Compute ----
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

                // ---- Phase 4: Store state (streaming L1) + output ----
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    xmem::lsc_block_store<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::streaming, xmem::cache_hint::uncached>(
                        state + s_base + vi * D,
                        cur_state.template select<64, 1>(HEAD_DIM * v));
                    xmem::lsc_block_store<float, 64,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::streaming, xmem::cache_hint::uncached>(
                        state + s_base + vi * D + 64,
                        cur_state.template select<64, 1>(HEAD_DIM * v + 64));
                }
                block_store<float, V_PER_THREAD>(output + qkv_base + tid * V_PER_THREAD, out_t);
            }
        );
    }).wait();
}

// ============================================================
// CPU Reference — decode (T=1)
// ============================================================
void cpu_gla_decode(
    const std::vector<float>& q, const std::vector<float>& k,
    const std::vector<float>& v, const std::vector<float>& g,
    std::vector<float>& state, std::vector<float>& output,
    int B, int H, int D, float scale)
{
    for (int b = 0; b < B; b++)
    for (int h = 0; h < H; h++) {
        float* s = &state[b*H*D*D + h*D*D];
        const float expg = std::exp(g[b*H + h]);
        const float* qt  = &q[b*H*D + h*D];
        const float* kt  = &k[b*H*D + h*D];
        const float* vt  = &v[b*H*D + h*D];
        float*       ot  = &output[b*H*D + h*D];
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

// ============================================================
// Verification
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
        if (diff > 0.01f && (std::abs(cpu[i]) < 1e-6f || diff / std::abs(cpu[i]) > 0.01f)) {
            if (errors < 5) std::cout << "  Err[" << i << "]: GPU=" << gpu[i] << " CPU=" << cpu[i] << "\n";
            errors++;
        }
    }
    std::cout << "  " << name << " -- Max diff: " << max_diff << "  Errors: " << errors << "/" << n << "\n";
    return errors == 0;
}

// ============================================================
// Correctness test for decode
// ============================================================
template<int THREADS, int V>
bool test_decode_correctness(sycl::queue& q, int B, int H, int D, float scale, const char* name) {
    std::cout << "\n--- Decode correctness: " << name << " (B=" << B << " H=" << H << ") ---\n";

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

    const size_t qkv_n = (size_t)B * H * D;       // T=1
    const size_t g_n   = (size_t)B * H;
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<float> hq(qkv_n), hk(qkv_n), hv(qkv_n), hg(g_n);
    std::vector<float> hs(s_n), ho(qkv_n);
    for (auto& x : hq) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
    for (auto& x : hk) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
    for (auto& x : hv) { x = dist(gen); if (std::abs(x)<1e-4f) x=1e-4f; }
    for (auto& x : hg) { x = gdist(gen); if (std::abs(x)<1e-4f) x=-1e-4f; }
    // Non-zero initial state (CPU layout: [ki][vi])
    for (auto& x : hs) { x = dist(gen) * 0.1f; if (std::abs(x)<1e-5f) x=1e-5f; }

    auto scpu = hs;
    cpu_gla_decode(hq, hk, hv, hg, scpu, ho, B, H, D, scale);

    // GPU uses transposed state layout: [vi][ki] instead of CPU's [ki][vi]
    // Transpose initial state before uploading
    std::vector<float> hs_gpu_init(s_n);
    for (int bb = 0; bb < B; bb++)
    for (int hh = 0; hh < H; hh++)
    for (int ki = 0; ki < D; ki++)
    for (int vi = 0; vi < D; vi++)
        hs_gpu_init[bb*H*D*D + hh*D*D + vi*D + ki] = hs[bb*H*D*D + hh*D*D + ki*D + vi];

    auto dq = malloc_device<float>(qkv_n, q), dk = malloc_device<float>(qkv_n, q);
    auto dv = malloc_device<float>(qkv_n, q), dg = malloc_device<float>(g_n, q);
    auto ds = malloc_device<float>(s_n, q),    dout = malloc_device<float>(qkv_n, q);

    q.memcpy(dq, hq.data(), qkv_n*4).wait(); q.memcpy(dk, hk.data(), qkv_n*4).wait();
    q.memcpy(dv, hv.data(), qkv_n*4).wait(); q.memcpy(dg, hg.data(), g_n*4).wait();
    q.memcpy(ds, hs_gpu_init.data(), s_n*4).wait();

    esimd_gla_decode_kernel<THREADS, V>(dq, dk, dv, dg, ds, dout, B, H, D, scale, q);

    std::vector<float> ho_gpu(qkv_n), hs_gpu(s_n);
    q.memcpy(ho_gpu.data(), dout, qkv_n*4).wait();
    q.memcpy(hs_gpu.data(), ds, s_n*4).wait();

    bool ok_out = verify_fp32(ho_gpu, ho, (int)qkv_n, (std::string(name)+" output").c_str());

    // State check (GPU: [vi,ki], CPU: [ki,vi])
    int serr = 0; float smax = 0.0f;
    for (int b = 0; b < B; b++)
    for (int h2 = 0; h2 < H; h2++)
    for (int vi = 0; vi < D; vi++)
    for (int ki = 0; ki < D; ki++) {
        float gs = hs_gpu[b*H*D*D + h2*D*D + vi*D + ki];
        float cs = scpu[b*H*D*D + h2*D*D + ki*D + vi];
        float d = std::abs(gs - cs);
        smax = std::max(smax, d);
        if (d > 0.01f) serr++;
    }
    std::cout << "  " << name << " state -- Max diff: " << smax << "  Errors: " << serr << "/" << s_n << "\n";

    free(dq,q); free(dk,q); free(dv,q); free(dg,q); free(ds,q); free(dout,q);
    bool ok = ok_out && serr == 0;
    std::cout << "  " << name << ": " << (ok ? "PASSED" : "FAILED") << "\n";
    return ok;
}

// ============================================================
// Decode benchmark — μs-level needs 1000 iters for B=1
// ============================================================
template<typename KernelFunc>
double benchmark_decode(sycl::queue& q, int B, int H, int D, float scale,
                        const char* name, KernelFunc kernel_fn)
{
    constexpr int NBUF = 8;
    const size_t qkv_n = (size_t)B * H * D;
    const size_t g_n   = (size_t)B * H;
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<float*> dq(NBUF), dk(NBUF), dv(NBUF), dg(NBUF), ds(NBUF), dout(NBUF);
    for (int i = 0; i < NBUF; i++) {
        dq[i] = malloc_device<float>(qkv_n, q); dk[i] = malloc_device<float>(qkv_n, q);
        dv[i] = malloc_device<float>(qkv_n, q); dg[i] = malloc_device<float>(g_n, q);
        ds[i] = malloc_device<float>(s_n, q);    dout[i] = malloc_device<float>(qkv_n, q);

        std::mt19937 gen(42 + i * 137);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

        std::vector<float> tmp(std::max(qkv_n, s_n));
        for (size_t j = 0; j < qkv_n; j++) { tmp[j] = dist(gen); if (std::abs(tmp[j])<1e-4f) tmp[j]=1e-4f; }
        q.memcpy(dq[i], tmp.data(), qkv_n*4).wait();
        for (size_t j = 0; j < qkv_n; j++) { tmp[j] = dist(gen); if (std::abs(tmp[j])<1e-4f) tmp[j]=1e-4f; }
        q.memcpy(dk[i], tmp.data(), qkv_n*4).wait();
        for (size_t j = 0; j < qkv_n; j++) { tmp[j] = dist(gen); if (std::abs(tmp[j])<1e-4f) tmp[j]=1e-4f; }
        q.memcpy(dv[i], tmp.data(), qkv_n*4).wait();

        std::vector<float> tg(g_n);
        for (auto& x : tg) { x = gdist(gen); if (std::abs(x)<1e-4f) x=-1e-4f; }
        q.memcpy(dg[i], tg.data(), g_n*4).wait();

        // Non-zero state
        for (size_t j = 0; j < s_n; j++) { tmp[j] = dist(gen)*0.1f; if (std::abs(tmp[j])<1e-5f) tmp[j]=1e-5f; }
        q.memcpy(ds[i], tmp.data(), s_n*4).wait();
    }

    for (int i = 0; i < 20; i++)
        kernel_fn(dq[i%NBUF], dk[i%NBUF], dv[i%NBUF], dg[i%NBUF],
                  ds[i%NBUF], dout[i%NBUF], B, H, D, scale, q);

    // μs-level for B=1 → 1000 iters; ms-level for B≥16 → 100 iters
    const int ITERS = (B <= 4) ? 1000 : 100;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; i++)
        kernel_fn(dq[i%NBUF], dk[i%NBUF], dv[i%NBUF], dg[i%NBUF],
                  ds[i%NBUF], dout[i%NBUF], B, H, D, scale, q);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    // Decode traffic: state_in + state_out + q + k + v + g + output (all FP32)
    const size_t data_bytes = (2ULL * s_n + 4ULL * qkv_n + g_n) * sizeof(float);
    const double bw    = (data_bytes / 1e9) / (ms / 1e3);
    const double bw_ms = (data_bytes / (PTL_BW_GBS * 1e9)) * 1e3;

    bool is_us = (ms < 1.0);
    std::cout << std::fixed;
    std::cout << "  " << std::left << std::setw(24) << name;
    if (is_us)
        std::cout << std::setprecision(1) << std::right << std::setw(7) << ms*1000 << " us";
    else
        std::cout << std::setprecision(3) << std::right << std::setw(7) << ms << " ms";
    std::cout << "  |  " << std::setprecision(1) << std::setw(6) << bw << " GB/s"
              << " (" << std::setw(5) << bw / PTL_BW_GBS * 100 << "% BW)"
              << "  |  BW-lim=";
    if (bw_ms < 1.0)
        std::cout << std::setprecision(1) << bw_ms*1000 << " us";
    else
        std::cout << std::setprecision(3) << bw_ms << " ms";
    std::cout << "  |  " << std::setprecision(1) << ms / bw_ms << "x"
              << "\n";

    for (int i = 0; i < NBUF; i++) {
        free(dq[i],q); free(dk[i],q); free(dv[i],q);
        free(dg[i],q); free(ds[i],q); free(dout[i],q);
    }
    return ms;
}

// ============================================================
int main() {
  try {
    std::cout << "=== GLA Decode Kernel (T=1, FP32) — Intel PTL ===" << std::endl;
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list el) {
        for (auto& e : el) { try { std::rethrow_exception(e); } catch(std::exception& ex) { std::cerr << "SYCL async: " << ex.what() << std::endl; } }
    });
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

    const int D = HEAD_DIM;
    const int H = 32;
    const float scale = 1.0f / std::sqrt((float)D);

    // ============================================================
    // SECTION 1: Correctness
    // ============================================================
    std::cout << "=== Decode Correctness ===\n";
    bool ok1 = test_decode_correctness<32, 4>(q, 1, H, D, scale, "32t/V4 B=1");
    bool ok2 = test_decode_correctness<8, 16>(q, 1, H, D, scale, "8t/V16 B=1");
    bool ok3 = test_decode_correctness<32, 4>(q, 16, H, D, scale, "32t/V4 B=16");
    bool ok4 = test_decode_correctness<8, 16>(q, 16, H, D, scale, "8t/V16 B=16");

    if (!ok1 || !ok2 || !ok3 || !ok4) {
        std::cout << "\nAborting benchmarks due to correctness failure.\n";
        return 1;
    }
    std::cout << "\nAll decode correctness PASSED.\n";

    // ============================================================
    // SECTION 2: Roofline
    // ============================================================
    std::cout << "\n=== Decode Roofline (FP32, H=" << H << ") ===\n";
    for (int B : {1, 4, 16}) {
        size_t s_n = (size_t)B * H * D * D;
        size_t qkv_n = (size_t)B * H * D;
        size_t g_n = (size_t)B * H;
        size_t bytes = (2ULL * s_n + 4ULL * qkv_n + g_n) * 4;
        double bw_ms = (bytes / (PTL_BW_GBS * 1e9)) * 1e3;
        std::cout << "  B=" << std::setw(2) << B
                  << ": traffic=" << std::setprecision(1) << bytes/1e6 << " MB"
                  << "  BW-lim=" << std::setprecision(3) << bw_ms*1000 << " us"
                  << "  (" << std::setprecision(1) << bytes/1e6 << " MB / " << PTL_BW_GBS << " GB/s)\n";
    }

    // ============================================================
    // SECTION 3: Decode B=1, H=32
    // ============================================================
    {
        std::cout << "\n=== Decode B=1 H=" << H << " (launch-overhead bound) ===\n";
        benchmark_decode(q, 1, H, D, scale, "32t/V4",
            [](auto...a){ esimd_gla_decode_kernel<32,4>(a...); });
        benchmark_decode(q, 1, H, D, scale, "8t/V16",
            [](auto...a){ esimd_gla_decode_kernel<8,16>(a...); });
    }

    // ============================================================
    // SECTION 4: Decode B=4, H=32
    // ============================================================
    {
        std::cout << "\n=== Decode B=4 H=" << H << " ===\n";
        benchmark_decode(q, 4, H, D, scale, "32t/V4",
            [](auto...a){ esimd_gla_decode_kernel<32,4>(a...); });
        benchmark_decode(q, 4, H, D, scale, "8t/V16",
            [](auto...a){ esimd_gla_decode_kernel<8,16>(a...); });
    }

    // ============================================================
    // SECTION 5: Decode B=16, H=32 (should be BW-bound)
    // ============================================================
    {
        std::cout << "\n=== Decode B=16 H=" << H << " (should approach BW peak) ===\n";
        benchmark_decode(q, 16, H, D, scale, "32t/V4",
            [](auto...a){ esimd_gla_decode_kernel<32,4>(a...); });
        benchmark_decode(q, 16, H, D, scale, "8t/V16",
            [](auto...a){ esimd_gla_decode_kernel<8,16>(a...); });
    }

    // ============================================================
    // SECTION 6: Batch scaling (32t/V4)
    // ============================================================
    std::cout << "\n=== Decode Batch Scaling (32t/V4, H=" << H << ") ===\n";
    for (int B : {1, 2, 4, 8, 16}) {
        std::string nm = "32t/V4 B=" + std::to_string(B);
        benchmark_decode(q, B, H, D, scale, nm.c_str(),
            [](auto...a){ esimd_gla_decode_kernel<32,4>(a...); });
    }

    std::cout << "\n=== Summary ===\n";
    std::cout << "Decode is purely memory-bound (state dominates traffic).\n";
    std::cout << "B=1: launch-overhead bound (~5-10 us). Need B>=4 for BW-bound.\n";
    std::cout << "B=16: should approach BW peak (67 MB / 105 GB/s = 0.64 ms).\n";
    std::cout << "Split-phase + streaming L1 for state bypass are key optimizations.\n";

    return 0;
  } catch (sycl::exception& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
    return 1;
  } catch (std::exception& e) {
    std::cerr << "Exception: " << e.what() << std::endl;
    return 1;
  }
}
