// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_gla_recurrent_ptl_tuned.cpp — GLA Recurrent Kernel Tuning for Intel PTL
//
// Platform: PTL — 12 XE cores, ~104-105 GB/s sustained BW (BW_PROBE_SUSTAINED),
// ~50.4 TF FP16 XMX @ 2100 MHz locked (60 TF @ 2500 turbo), ~12.6 TF FP16 non-XMX
// @ 2100 MHz locked (15 TF @ 2500 turbo). Authoritative: skills/HW/xe3-ptl-12xe-b390/SKILL.md
//
// Algorithm:  h_t = exp(g_t) * h_{t-1} + k_t (x) v_t;  out_t = h_t @ q_t * scale
//
// Wave analysis for H=36 (= 12 cores × 3, full waves):
//
//   Config  | Threads | V  | EUs/WG(dGRF) | WGs/core | Concurrent | Waves | State/thread
//   --------|---------|----|--------------|-----------|-----------|---------|-----------
//   A       |   32    |  4 |      8       |     1    |    12     | 3       | 2 KB
//   B       |   16    |  8 |      4       |     2    |    24     | 2       | 4 KB
//   C       |    8    | 16 |      2       |     4    |    48     | 1       | 8 KB
//
// GDN reference: uses 8 threads with V=16, #pragma unroll inner loop.
// GLA follows same pattern — no barriers needed (threads are independent).
//
// Compile (doubleGRF required for 8t/V=16 config):
//   icpx esimd_gla_recurrent_ptl_tuned.cpp -o gla_ptl_tuned.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF"
//
// Run:
//   powershell.exe -Command "& './gla_ptl_tuned.exe'"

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

// PTL Hardware Constants (authoritative: skills/HW/xe3-ptl-12xe-b390/SKILL.md)
// BW reference = BW_PROBE_SUSTAINED ~104-105 GB/s; 105 used as the roofline constant
static constexpr double PTL_BW_GBS     = 105.0;
static constexpr double PTL_XE_CORES   = 12;
// FP32 XVE = 0.5x FP16 XVE @ 2100 MHz (12.6 / 2) per the HW skill's precision scaling
static constexpr double PTL_FP32_XVE_TF = 6.3;

// ============================================================
// Unified GLA v3 Recurrent Kernel — templated on THREADS and V
// ============================================================
// THREADS_PER_HEAD × V_PER_THREAD must equal HEAD_DIM (128).
//
// Config A: <32, 4>  — 3 waves on PTL (H=36)
// Config B: <16, 8>  — 2 waves on PTL (H=36)
// Config C: <8, 16>  — 1 wave on PTL  (H=36)   ← GDN-style, expected fastest
//
// GRF budget (doubleGRF = 16 KB/thread):
//   Config A: state=2KB + temps~1.5KB = 3.5KB  → plenty
//   Config B: state=4KB + temps~1.5KB = 5.5KB  → fine
//   Config C: state=8KB + temps~1.5KB = 9.5KB  → fits in 16KB
template<int THREADS_PER_HEAD, int V_PER_THREAD, int PREFETCH_DIST = 16>
void esimd_gla_v3_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(THREADS_PER_HEAD * V_PER_THREAD == HEAD_DIM,
                  "THREADS * V must equal HEAD_DIM");
    sycl::range<3> global_size(B, H, THREADS_PER_HEAD);
    sycl::range<3> local_size (1, 1, THREADS_PER_HEAD);
    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                // State: V_PER_THREAD rows of HEAD_DIM elements, FP32
                simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                // Load initial state (FP16 -> FP32)
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                // Running pointers
                const sycl::half* t_q   = (sycl::half*)query  + base_qkv;
                const sycl::half* t_k   = (sycl::half*)key    + base_qkv;
                const sycl::half* t_v   = (sycl::half*)value  + base_qkv;
                const sycl::half* t_g   = (sycl::half*)g      + base_g;
                sycl::half*       t_out = (sycl::half*)output  + base_qkv + tid * V_PER_THREAD;

                const int T_int = (int)T;
                const int T_pf  = T_int - PREFETCH_DIST;

                // --- Hot loop: with prefetch ---
                for (int t = 0; t < T_pf; t++) {
                    // Prefetch V_PER_THREAD elements for this thread's v-slice
                    xmem::lsc_prefetch<sycl::half, V_PER_THREAD,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_v + (int64_t)PREFETCH_DIST * qkv_stride + tid * V_PER_THREAD);
                    // All threads prefetch q, k, g (HW coalesces duplicates)
                    xmem::lsc_prefetch<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_q + (int64_t)PREFETCH_DIST * qkv_stride);
                    xmem::lsc_prefetch<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_k + (int64_t)PREFETCH_DIST * qkv_stride);
                    xmem::lsc_prefetch<sycl::half, 8,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_g + (int64_t)PREFETCH_DIST * g_stride);

                    float g_val = block_load<sycl::half, 1>(t_g);
                    const float exp_g = std::exp2(g_val * LOG2E);

                    const simd<float, HEAD_DIM> q_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_q);
                    const simd<float, HEAD_DIM> k_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_k);
                    const simd<float, V_PER_THREAD> v_t =
                        xmem::lsc_block_load<sycl::half, V_PER_THREAD,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            t_v + tid * V_PER_THREAD);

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
                    xmem::lsc_block_store<sycl::half, V_PER_THREAD,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        t_out, simd<sycl::half, V_PER_THREAD>(out_t));

                    t_q += qkv_stride; t_k += qkv_stride; t_v += qkv_stride;
                    t_g += g_stride;   t_out += qkv_stride;
                }

                // --- Tail loop: no prefetch ---
                for (int t = T_pf; t < T_int; t++) {
                    float g_val = block_load<sycl::half, 1>(t_g);
                    const float exp_g = std::exp2(g_val * LOG2E);

                    const simd<float, HEAD_DIM> q_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_q);
                    const simd<float, HEAD_DIM> k_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_k);
                    const simd<float, V_PER_THREAD> v_t =
                        xmem::lsc_block_load<sycl::half, V_PER_THREAD,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            t_v + tid * V_PER_THREAD);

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
                    xmem::lsc_block_store<sycl::half, V_PER_THREAD,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        t_out, simd<sycl::half, V_PER_THREAD>(out_t));

                    t_q += qkv_stride; t_k += qkv_stride; t_v += qkv_stride;
                    t_g += g_stride;   t_out += qkv_stride;
                }

                // Store final state (FP32 -> FP16)
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v))));
                }
            }
        );
    }).wait();
}

// ============================================================
// CPU Reference (FP32)
// ============================================================
void cpu_gla(
    const std::vector<float>& q, const std::vector<float>& k,
    const std::vector<float>& v, const std::vector<float>& g,
    std::vector<float>& state, std::vector<float>& output,
    int B, int T, int H, int D, float scale)
{
    for (int b = 0; b < B; b++)
    for (int h = 0; h < H; h++) {
        float* s = &state[b*H*D*D + h*D*D];
        for (int t = 0; t < T; t++) {
            const float expg = std::exp(g[b*T*H + t*H + h]);
            const float* qt  = &q[b*T*H*D + t*H*D + h*D];
            const float* kt  = &k[b*T*H*D + t*H*D + h*D];
            const float* vt  = &v[b*T*H*D + t*H*D + h*D];
            float*       ot  = &output[b*T*H*D + t*H*D + h*D];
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
// Verification (NaN-first)
// ============================================================
bool verify(const std::vector<sycl::half>& gpu,
            const std::vector<float>& cpu, int n, const char* name)
{
    int nan_count = 0;
    for (int i = 0; i < n; i++)
        if (std::isnan((float)gpu[i])) nan_count++;
    if (nan_count > 0) {
        std::cout << "  " << name << " FAIL: " << nan_count << " NaN values!\n";
        return false;
    }

    int   errors   = 0;
    float max_diff = 0.0f;
    for (int i = 0; i < n; i++) {
        float gv   = (float)gpu[i];
        float cv   = cpu[i];
        float diff = std::abs(gv - cv);
        max_diff   = std::max(max_diff, diff);
        if (diff > 0.1f && (std::abs(cv) < 1e-6f || diff / std::abs(cv) > 0.02f)) {
            if (errors < 5)
                std::cout << "  Err[" << i << "]: GPU=" << gv
                          << " CPU=" << cv << " diff=" << diff << "\n";
            errors++;
        }
    }
    std::cout << "  " << name << " -- Max diff: " << max_diff
              << "  Errors: " << errors << "/" << n << "\n";
    return errors == 0;
}

bool verify_state(const std::vector<sycl::half>& gpu_state,
                  const std::vector<float>& cpu_state,
                  int H, int D, const char* name)
{
    const int s_n = H * D * D;
    int nan_count = 0;
    for (int i = 0; i < s_n; i++)
        if (std::isnan((float)gpu_state[i])) nan_count++;
    if (nan_count > 0) {
        std::cout << "  " << name << " state FAIL: " << nan_count << " NaN!\n";
        return false;
    }
    int state_errs = 0; float max_sdiff = 0.0f;
    for (int hh = 0; hh < H; hh++)
    for (int vi = 0; vi < D; vi++)
    for (int kk = 0; kk < D; kk++) {
        float gpu_s = float(gpu_state[hh*D*D + vi*D + kk]);
        float cpu_s = cpu_state[hh*D*D + kk*D + vi];
        float diff = std::abs(gpu_s - cpu_s);
        max_sdiff = std::max(max_sdiff, diff);
        if (diff > 0.1f) {
            if (state_errs < 5)
                std::cout << "  StateErr[h=" << hh << ",vi=" << vi << ",k=" << kk
                          << "]: GPU=" << gpu_s << " CPU=" << cpu_s << " diff=" << diff << "\n";
            state_errs++;
        }
    }
    std::cout << "  " << name << " state -- Max diff: " << max_sdiff
              << "  Errors: " << state_errs << "/" << s_n << "\n";
    return state_errs == 0;
}

// ============================================================
// Correctness test for one config
// ============================================================
template<int THREADS, int V>
bool test_correctness(sycl::queue& q, int B, int H, int D, float scale,
                      const char* config_name)
{
    const int T_test = 512;
    std::cout << "\n--- Correctness: " << config_name
              << " (T=" << T_test << ", H=" << H << ") ---\n";

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

    const size_t qkv_n = (size_t)B * T_test * H * D;
    const size_t g_n   = (size_t)B * T_test * H;
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<float> hq(qkv_n), hk(qkv_n), hv(qkv_n),
                       hg(g_n), hs(s_n, 0.0f), ho(qkv_n);
    for (auto& x : hq) { x = dist(gen); if (std::abs(x) < 1e-4f) x = 1e-4f; }
    for (auto& x : hk) { x = dist(gen); if (std::abs(x) < 1e-4f) x = 1e-4f; }
    for (auto& x : hv) { x = dist(gen); if (std::abs(x) < 1e-4f) x = 1e-4f; }
    for (auto& x : hg) { x = gdist(gen); if (std::abs(x) < 1e-4f) x = -1e-4f; }

    auto scpu = hs;
    cpu_gla(hq, hk, hv, hg, scpu, ho, B, T_test, H, D, scale);

    auto cvt = [](const std::vector<float>& f) {
        std::vector<sycl::half> h(f.size());
        for (size_t i = 0; i < f.size(); i++) h[i] = sycl::half(f[i]);
        return h;
    };
    auto hq16 = cvt(hq), hk16 = cvt(hk), hv16 = cvt(hv), hg16 = cvt(hg);
    std::vector<sycl::half> hs16(s_n, sycl::half(0.0f));

    auto dq   = malloc_device<sycl::half>(qkv_n, q);
    auto dk   = malloc_device<sycl::half>(qkv_n, q);
    auto dv   = malloc_device<sycl::half>(qkv_n, q);
    auto dg   = malloc_device<sycl::half>(g_n,   q);
    auto ds   = malloc_device<sycl::half>(s_n,   q);
    auto dout = malloc_device<sycl::half>(qkv_n, q);

    q.memcpy(dq, hq16.data(), qkv_n*2).wait();
    q.memcpy(dk, hk16.data(), qkv_n*2).wait();
    q.memcpy(dv, hv16.data(), qkv_n*2).wait();
    q.memcpy(dg, hg16.data(), g_n*2).wait();
    q.memcpy(ds, hs16.data(), s_n*2).wait();

    esimd_gla_v3_kernel<THREADS, V, 16>(
        (uint8_t*)dq, (uint8_t*)dk, (uint8_t*)dv, (uint8_t*)dg,
        (uint8_t*)ds, (uint8_t*)dout, B, T_test, H, D, scale, q);

    std::vector<sycl::half> ho_gpu(qkv_n);
    q.memcpy(ho_gpu.data(), dout, qkv_n*2).wait();
    bool ok_out = verify(ho_gpu, ho, (int)qkv_n, config_name);

    std::vector<sycl::half> hs_gpu(s_n);
    q.memcpy(hs_gpu.data(), ds, s_n*2).wait();
    bool ok_state = verify_state(hs_gpu, scpu, H, D, config_name);

    free(dq, q); free(dk, q); free(dv, q);
    free(dg, q); free(ds, q); free(dout, q);

    bool ok = ok_out && ok_state;
    std::cout << "  " << config_name << ": " << (ok ? "PASSED" : "FAILED") << "\n";
    return ok;
}

// ============================================================
// Benchmark helper — cache-busting, proper init, PTL roofline
// ============================================================
template<typename KernelFunc>
double benchmark(sycl::queue& q, int B, int T, int H, int D, float scale,
               const char* name, KernelFunc kernel_fn)
{
    constexpr int NBUF = 8;
    const size_t qkv_n = (size_t)B * T * H * D;
    const size_t g_n   = (size_t)B * T * H;
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<sycl::half*> dq(NBUF), dk(NBUF), dv(NBUF),
                              dg(NBUF), ds(NBUF), dout(NBUF);
    for (int i = 0; i < NBUF; i++) {
        dq[i]   = malloc_device<sycl::half>(qkv_n, q);
        dk[i]   = malloc_device<sycl::half>(qkv_n, q);
        dv[i]   = malloc_device<sycl::half>(qkv_n, q);
        dg[i]   = malloc_device<sycl::half>(g_n,   q);
        ds[i]   = malloc_device<sycl::half>(s_n,   q);
        dout[i] = malloc_device<sycl::half>(qkv_n, q);

        std::mt19937 gen(42 + i * 137);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

        std::vector<sycl::half> tmp_q(qkv_n), tmp_k(qkv_n), tmp_v(qkv_n);
        for (size_t j = 0; j < qkv_n; j++) {
            float vq = dist(gen); if (std::abs(vq) < 1e-4f) vq = 1e-4f;
            float vk = dist(gen); if (std::abs(vk) < 1e-4f) vk = 1e-4f;
            float vv = dist(gen); if (std::abs(vv) < 1e-4f) vv = 1e-4f;
            tmp_q[j] = sycl::half(vq);
            tmp_k[j] = sycl::half(vk);
            tmp_v[j] = sycl::half(vv);
        }
        q.memcpy(dq[i], tmp_q.data(), qkv_n*2).wait();
        q.memcpy(dk[i], tmp_k.data(), qkv_n*2).wait();
        q.memcpy(dv[i], tmp_v.data(), qkv_n*2).wait();

        std::vector<sycl::half> tg(g_n);
        for (size_t j = 0; j < g_n; j++) {
            float gv = gdist(gen); if (std::abs(gv) < 1e-4f) gv = -1e-4f;
            tg[j] = sycl::half(gv);
        }
        q.memcpy(dg[i], tg.data(), g_n*2).wait();

        std::vector<sycl::half> ts(s_n, sycl::half(0.0f));
        q.memcpy(ds[i], ts.data(), s_n*2).wait();
    }

    // Warmup: 20 iters
    for (int i = 0; i < 20; i++) {
        kernel_fn((uint8_t*)dq[i%NBUF], (uint8_t*)dk[i%NBUF],
                  (uint8_t*)dv[i%NBUF], (uint8_t*)dg[i%NBUF],
                  (uint8_t*)ds[i%NBUF], (uint8_t*)dout[i%NBUF],
                  B, T, H, D, scale, q);
    }

    // Timed: 100 iters (ms-level kernel)
    constexpr int ITERS = 100;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; i++) {
        kernel_fn((uint8_t*)dq[i%NBUF], (uint8_t*)dk[i%NBUF],
                  (uint8_t*)dv[i%NBUF], (uint8_t*)dg[i%NBUF],
                  (uint8_t*)ds[i%NBUF], (uint8_t*)dout[i%NBUF],
                  B, T, H, D, scale, q);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    // Traffic: Q+K+V+output (4×qkv_n) + g + state_in + state_out, all FP16
    const size_t data_bytes = (4ULL * qkv_n + g_n + 2ULL * s_n) * sizeof(sycl::half);
    const double bw = (data_bytes / 1e9) / (ms / 1e3);
    const double bw_ms = (data_bytes / (PTL_BW_GBS * 1e9)) * 1e3;

    for (int i = 0; i < NBUF; i++) {
        free(dq[i],q); free(dk[i],q); free(dv[i],q);
        free(dg[i],q); free(ds[i],q); free(dout[i],q);
    }
    return ms;
}

// ============================================================
// Main
// ============================================================
int main() {
    std::cout << "=== GLA Recurrent Kernel Tuning — Intel PTL ===\n";
    sycl::queue q(sycl::gpu_selector_v);
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n\n";

    const int   B     = 1;
    const int   H     = 36;   // 12 cores × 3 = 36 → exactly 3 full waves at 32t
    const int   D     = HEAD_DIM;
    const float scale = 1.0f / std::sqrt((float)D);

    // ============================================================
    // Wave count analysis
    // ============================================================
    std::cout << "=== Wave Count Analysis (H=" << H << ", PTL " << (int)PTL_XE_CORES << " cores) ===\n";
    std::cout << "  Config A: 32t, V=4   → 1 WG/core → 12 concurrent → ceil(36/12)=3 waves\n";
    std::cout << "  Config B: 16t, V=8   → 2 WG/core → 24 concurrent → ceil(36/24)=2 waves\n";
    std::cout << "  Config C:  8t, V=16  → 4 WG/core → 48 concurrent → ceil(36/48)=1 wave\n";
    std::cout << "  (All with doubleGRF)\n\n";

    // ============================================================
    // SECTION 1: Correctness for all 3 configs
    // ============================================================
    std::cout << "=== Correctness Tests ===\n";
    bool ok_a = test_correctness<32, 4>(q, B, H, D, scale, "32t/V4");
    bool ok_b = test_correctness<16, 8>(q, B, H, D, scale, "16t/V8");
    bool ok_c = test_correctness<8, 16>(q, B, H, D, scale, "8t/V16");

    if (!ok_a || !ok_b || !ok_c) {
        std::cout << "\nAborting benchmarks due to correctness failure.\n";
        return 1;
    }
    std::cout << "\nAll configs PASSED correctness.\n";

    // ============================================================
    // SECTION 2: Benchmark all configs
    // ============================================================
    auto print_result = [&](const char* config, double ms, int waves,
                            int B, int T, int H, int D) {
        const size_t qkv_n = (size_t)B * T * H * D;
        const size_t g_n   = (size_t)B * T * H;
        const size_t s_n   = (size_t)B * H * D * D;
        const size_t data_bytes = (4ULL * qkv_n + g_n + 2ULL * s_n) * sizeof(sycl::half);
        const double bw = (data_bytes / 1e9) / (ms / 1e3);
        const double bw_ms = (data_bytes / (PTL_BW_GBS * 1e9)) * 1e3;
        double per_wave_ms = ms / waves;
        double per_step_us = per_wave_ms / T * 1e3;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "  " << config << ": " << ms << " ms"
                  << "  |  " << std::setprecision(1) << bw << " GB/s"
                  << " (" << bw / PTL_BW_GBS * 100 << "% BW)"
                  << "  |  " << waves << " wave(s)"
                  << "  |  " << std::setprecision(3) << per_wave_ms << " ms/wave"
                  << "  |  " << std::setprecision(3) << per_step_us << " us/step"
                  << "  |  " << std::setprecision(1) << ms / bw_ms << "x BW-lim"
                  << "\n";
    };

    std::cout << "\n=== Benchmarks (B=1, H=" << H << ", D=128) ===\n";

    // ----- T = 8192 -----
    {
        const int T = 8192;
        std::cout << "\n--- T=" << T << " ---\n";

        double ms_a = benchmark(q, B, T, H, D, scale, "32t/V4",
            [](auto...a){ esimd_gla_v3_kernel<32,4,16>(a...); });
        print_result("32t/V4  (3 waves)", ms_a, 3, B, T, H, D);

        double ms_b = benchmark(q, B, T, H, D, scale, "16t/V8",
            [](auto...a){ esimd_gla_v3_kernel<16,8,16>(a...); });
        print_result("16t/V8  (2 waves)", ms_b, 2, B, T, H, D);

        double ms_c = benchmark(q, B, T, H, D, scale, "8t/V16",
            [](auto...a){ esimd_gla_v3_kernel<8,16,16>(a...); });
        print_result("8t/V16  (1 wave) ", ms_c, 1, B, T, H, D);

        std::cout << "\n  Speedup 16t vs 32t: " << std::setprecision(2) << ms_a / ms_b << "x\n";
        std::cout << "  Speedup  8t vs 32t: " << ms_a / ms_c << "x\n";
    }

    // ----- T = 4096 -----
    {
        const int T = 4096;
        std::cout << "\n--- T=" << T << " ---\n";

        double ms_a = benchmark(q, B, T, H, D, scale, "32t/V4",
            [](auto...a){ esimd_gla_v3_kernel<32,4,16>(a...); });
        print_result("32t/V4  (3 waves)", ms_a, 3, B, T, H, D);

        double ms_b = benchmark(q, B, T, H, D, scale, "16t/V8",
            [](auto...a){ esimd_gla_v3_kernel<16,8,16>(a...); });
        print_result("16t/V8  (2 waves)", ms_b, 2, B, T, H, D);

        double ms_c = benchmark(q, B, T, H, D, scale, "8t/V16",
            [](auto...a){ esimd_gla_v3_kernel<8,16,16>(a...); });
        print_result("8t/V16  (1 wave) ", ms_c, 1, B, T, H, D);

        std::cout << "\n  Speedup 16t vs 32t: " << std::setprecision(2) << ms_a / ms_b << "x\n";
        std::cout << "  Speedup  8t vs 32t: " << ms_a / ms_c << "x\n";
    }

    // ----- T = 16384 -----
    {
        const int T = 16384;
        std::cout << "\n--- T=" << T << " ---\n";

        double ms_a = benchmark(q, B, T, H, D, scale, "32t/V4",
            [](auto...a){ esimd_gla_v3_kernel<32,4,16>(a...); });
        print_result("32t/V4  (3 waves)", ms_a, 3, B, T, H, D);

        double ms_b = benchmark(q, B, T, H, D, scale, "16t/V8",
            [](auto...a){ esimd_gla_v3_kernel<16,8,16>(a...); });
        print_result("16t/V8  (2 waves)", ms_b, 2, B, T, H, D);

        double ms_c = benchmark(q, B, T, H, D, scale, "8t/V16",
            [](auto...a){ esimd_gla_v3_kernel<8,16,16>(a...); });
        print_result("8t/V16  (1 wave) ", ms_c, 1, B, T, H, D);

        std::cout << "\n  Speedup 16t vs 32t: " << std::setprecision(2) << ms_a / ms_b << "x\n";
        std::cout << "  Speedup  8t vs 32t: " << ms_a / ms_c << "x\n";
    }

    // ============================================================
    // SECTION 3: Per-step latency analysis
    // ============================================================
    std::cout << "\n=== Per-Step Latency Analysis ===\n";
    std::cout << "For recurrent kernels bound by serial per-step dependency latency, total_time = waves × T × step_latency.\n";
    std::cout << "Reducing waves is valuable ONLY if per-step latency doesn't grow proportionally.\n";
    std::cout << "Sweet spot: fewer waves × modest per-step increase = net win.\n";

    // ============================================================
    // SECTION 4: Also test H=32 to compare with previous results
    // ============================================================
    {
        const int H2 = 32;
        const int T  = 8192;
        std::cout << "\n=== Comparison: H=" << H2 << ", T=" << T << " ===\n";
        // 32t: ceil(32/12)=3 waves (last wave: 8/12 cores used = 67%)
        // 16t: ceil(32/24)=2 waves (last wave: 8/24 WGs = 33% filled? No, 32-24=8 WGs on 4 cores)
        //  8t: ceil(32/48)=1 wave  (32/48 = 67% of cores used)

        double ms_a = benchmark(q, B, T, H2, D, scale, "32t/V4 H=32",
            [](auto...a){ esimd_gla_v3_kernel<32,4,16>(a...); });
        print_result("32t/V4  (3 waves)", ms_a, 3, B, T, H2, D);

        double ms_b = benchmark(q, B, T, H2, D, scale, "16t/V8 H=32",
            [](auto...a){ esimd_gla_v3_kernel<16,8,16>(a...); });
        print_result("16t/V8  (2 waves)", ms_b, 2, B, T, H2, D);

        double ms_c = benchmark(q, B, T, H2, D, scale, "8t/V16 H=32",
            [](auto...a){ esimd_gla_v3_kernel<8,16,16>(a...); });
        print_result("8t/V16  (1 wave) ", ms_c, 1, B, T, H2, D);

        std::cout << "\n  Speedup 16t vs 32t: " << std::setprecision(2) << ms_a / ms_b << "x\n";
        std::cout << "  Speedup  8t vs 32t: " << ms_a / ms_c << "x\n";
    }

    std::cout << "\n=== Summary ===\n";
    std::cout << "Wave reduction strategy:\n";
    std::cout << "  32t/V4:  most threads, least per-step work, most waves\n";
    std::cout << "  16t/V8:  2x per-step work, half the waves\n";
    std::cout << "   8t/V16: 4x per-step work, 1/3 the waves (GDN-style)\n";
    std::cout << "Trade-off: fewer waves vs heavier per-step compute.\n";
    std::cout << "Best config depends on whether wave reduction > step overhead.\n";

    return 0;
}
