// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_gdn_bench.cpp — Benchmark harness for esimd_Gated_delta_net_ref.cpp
//
// GateDeltaNet recurrent (per timestep, per head):
//   state *= exp(g)                          (decay)
//   kv_mem[v] = sum_k(state[v,k] * k[k])    (state @ k)
//   delta[v]  = (v[v] - kv_mem[v]) * beta   (correction)
//   state[v,k] += k[k] * delta[v]           (rank-1 update)
//   output[v]  = sum_k(state[v,k] * q[k])   (readout)
//
// Memory traffic per timestep per head (FP16):
//   q(256) + k(256) + v(256) + g(2) + beta(2) + out(256) = 1028 bytes
//   (same as GLA: 1026 bytes — essentially identical BW limit)

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

// ---- Include the kernel (it's a template header) ----
#include <cmath>  // before the reference file, which uses std::exp
#include "esimd_gated_delta_net_ref.cpp"

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <iomanip>
#include <algorithm>

// ---------------------------------------------------------------------------
// CPU Reference (l2norm disabled, matches GPU config)
// State layout: [H, D, D]  → state[h, v, k]  (v=row, k=col)
// ---------------------------------------------------------------------------
void cpu_gdn(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& g,
    const std::vector<float>& beta,
    std::vector<float>& state,
    std::vector<float>& output,
    int B, int T, int H, int D, float scale)
{
    for (int b = 0; b < B; b++)
    for (int h = 0; h < H; h++) {
        float* s = &state[b * H * D * D + h * D * D];
        for (int t = 0; t < T; t++) {
            const float  exp_g  = std::exp(g[b*T*H + t*H + h]);
            const float  bet    = beta[b*T*H + t*H + h];
            const float* q_t    = &q   [b*T*H*D + t*H*D + h*D];
            const float* k_t    = &k   [b*T*H*D + t*H*D + h*D];
            const float* v_t    = &v   [b*T*H*D + t*H*D + h*D];
            float*       o_t    = &output[b*T*H*D + t*H*D + h*D];

            // decay: state[v,k] *= exp_g
            for (int vi = 0; vi < D; vi++)
                for (int ki = 0; ki < D; ki++)
                    s[vi*D + ki] *= exp_g;

            // kv_mem[v] = state[v,:] dot k
            std::vector<float> kv_mem(D, 0.0f);
            for (int vi = 0; vi < D; vi++)
                for (int ki = 0; ki < D; ki++)
                    kv_mem[vi] += s[vi*D + ki] * k_t[ki];

            // delta[v] = (v[v] - kv_mem[v]) * beta
            std::vector<float> delta(D);
            for (int vi = 0; vi < D; vi++)
                delta[vi] = (v_t[vi] - kv_mem[vi]) * bet;

            // state[v,k] += k[k] * delta[v]
            for (int vi = 0; vi < D; vi++)
                for (int ki = 0; ki < D; ki++)
                    s[vi*D + ki] += k_t[ki] * delta[vi];

            // output[v] = state[v,:] dot q  (with scale)
            for (int vi = 0; vi < D; vi++) {
                float sum = 0.0f;
                for (int ki = 0; ki < D; ki++) sum += s[vi*D + ki] * q_t[ki];
                o_t[vi] = sum * scale;
            }
        }
    }
}

bool verify(const std::vector<sycl::half>& gpu,
            const std::vector<float>& cpu, int n)
{
    int   errors   = 0;
    float max_diff = 0.0f;
    for (int i = 0; i < n; i++) {
        float g    = (float)gpu[i];
        float c    = cpu[i];
        float diff = std::abs(g - c);
        max_diff   = std::max(max_diff, diff);
        if (diff > 0.1f && (std::abs(c) < 1e-6f || diff / std::abs(c) > 0.02f)) {
            if (errors < 5)
                std::cout << "  Err[" << i << "]: GPU=" << g << " CPU=" << c
                          << " diff=" << diff << "\n";
            errors++;
        }
    }
    std::cout << "  Max diff: " << max_diff
              << "  Errors: " << errors << "/" << n << "\n";
    return errors == 0;
}

// ---------------------------------------------------------------------------
// Benchmark helper
// ---------------------------------------------------------------------------
template<typename KernelFunc>
void benchmark(sycl::queue& q, int B, int T, int H, int D, float scale, float eps,
               const char* name, KernelFunc kernel_fn)
{
    std::cout << "\n=== " << name << " (T=" << T << ") ===\n";

    std::mt19937 gen(99);
    std::uniform_real_distribution<float> dist (-1.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

    constexpr int NBUF = 8;
    const size_t qkv_n = (size_t)B * T * H * D;
    const size_t gb_n  = (size_t)B * T * H;   // g and beta
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<sycl::half*> dq(NBUF), dk(NBUF), dv(NBUF),
                              dg(NBUF), db(NBUF),
                              ds(NBUF), dout(NBUF);

    for (int i = 0; i < NBUF; i++) {
        dq[i]   = malloc_device<sycl::half>(qkv_n, q);
        dk[i]   = malloc_device<sycl::half>(qkv_n, q);
        dv[i]   = malloc_device<sycl::half>(qkv_n, q);
        dg[i]   = malloc_device<sycl::half>(gb_n,  q);
        db[i]   = malloc_device<sycl::half>(gb_n,  q);
        ds[i]   = malloc_device<sycl::half>(s_n,   q);
        dout[i] = malloc_device<sycl::half>(qkv_n, q);

        std::vector<sycl::half> tmp(qkv_n);
        for (auto& x : tmp) x = sycl::half(dist(gen));
        q.memcpy(dq[i], tmp.data(), qkv_n*2).wait();
        q.memcpy(dk[i], tmp.data(), qkv_n*2).wait();
        q.memcpy(dv[i], tmp.data(), qkv_n*2).wait();

        std::vector<sycl::half> tg(gb_n);
        for (auto& x : tg) x = sycl::half(gdist(gen));
        q.memcpy(dg[i], tg.data(), gb_n*2).wait();

        std::vector<sycl::half> tb(gb_n);
        for (auto& x : tb) x = sycl::half(dist(gen));
        q.memcpy(db[i], tb.data(), gb_n*2).wait();

        std::vector<sycl::half> ts(s_n, sycl::half(0.0f));
        q.memcpy(ds[i], ts.data(), s_n*2).wait();
    }

    // Warmup
    for (int i = 0; i < 5; i++) {
        kernel_fn((uint8_t*)dq[i%NBUF], (uint8_t*)dk[i%NBUF],
                  (uint8_t*)dv[i%NBUF], (uint8_t*)dg[i%NBUF],
                  (uint8_t*)db[i%NBUF], (uint8_t*)ds[i%NBUF],
                  (uint8_t*)dout[i%NBUF],
                  H, D, T, B, scale, eps, q);
        q.wait();
    }

    constexpr int ITERS = 100;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; i++) {
        kernel_fn((uint8_t*)dq[i%NBUF], (uint8_t*)dk[i%NBUF],
                  (uint8_t*)dv[i%NBUF], (uint8_t*)dg[i%NBUF],
                  (uint8_t*)db[i%NBUF], (uint8_t*)ds[i%NBUF],
                  (uint8_t*)dout[i%NBUF],
                  H, D, T, B, scale, eps, q);
        q.wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double,std::milli>(t1-t0).count() / ITERS;

    // Traffic: q+k+v+output (qkv_n each) + g+beta (gb_n each) — state amortised
    const size_t data_bytes = (4ULL*qkv_n + 2ULL*gb_n) * sizeof(sycl::half);
    const double bw         = (data_bytes / 1e9) / (ms / 1e3);

    // Compute: ~5×B×T×H×D² (decay + kv_mem + delta(≈0) + state_update + output)
    const size_t ops         = 5ULL * B * T * H * D * D;
    const double tflops      = (ops / 1e12) / (ms / 1e3);

    const double bw_ms      = (data_bytes / 520e9) * 1e3;
    const double compute_ms = (ops / 11.25e12) * 1e3;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Time    : " << ms << " ms\n";
    std::cout << "BW      : " << bw << " GB/s  (" << bw/520.0*100 << "% of 520)\n";
    std::cout << "Compute : " << tflops << " TF\n";
    std::cout << "Roofline: BW-limit=" << bw_ms << "ms  "
              << "Compute-limit(11.25TF)=" << compute_ms << "ms  "
              << "Actual=" << ms << "ms\n";
    if (ms > bw_ms * 1.5)
        std::cout << "  => SERIAL-DEP OR HOST-DISPATCH BOUND (actual " << ms/bw_ms << "x slower than BW limit; check dispatch gaps before blaming host)\n";
    else if (ms > bw_ms * 1.05)
        std::cout << "  => MEMORY BW BOUND\n";
    else
        std::cout << "  => AT/NEAR BW ROOFLINE\n";

    for (int i = 0; i < NBUF; i++) {
        free(dq[i],q); free(dk[i],q); free(dv[i],q);
        free(dg[i],q); free(db[i],q); free(ds[i],q); free(dout[i],q);
    }
}

// ---------------------------------------------------------------------------
int main() {
    std::cout << "=== GateDeltaNet Recurrent Kernel Benchmark ===\n";
    sycl::queue q(sycl::gpu_selector_v);
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n\n";

    const int   B     = 1;
    const int   H     = 32;
    const int   D     = 128;
    const float scale = 1.0f / std::sqrt((float)D);

    // ---- Correctness (T=512, ref config: barrier every step) ----
    const int T_test = 512;
    std::cout << "=== Correctness (T=" << T_test << ", threads=32, no-prefetch) ===\n";

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist (-1.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

    const size_t qkv_n = (size_t)B*T_test*H*D;
    const size_t gb_n  = (size_t)B*T_test*H;
    const size_t s_n   = (size_t)B*H*D*D;

    std::vector<float> hq(qkv_n), hk(qkv_n), hv(qkv_n),
                       hg(gb_n), hbeta(gb_n),
                       hs(s_n, 0.0f), ho(qkv_n);
    for (auto& x : hq)    x = dist(gen);
    for (auto& x : hk)    x = dist(gen);
    for (auto& x : hv)    x = dist(gen);
    for (auto& x : hg)    x = gdist(gen);
    for (auto& x : hbeta) x = dist(gen);

    auto scpu = hs;
    cpu_gdn(hq, hk, hv, hg, hbeta, scpu, ho, B, T_test, H, D, scale);

    // convert to fp16
    auto cvt = [](const std::vector<float>& f) {
        std::vector<sycl::half> h(f.size());
        for (size_t i = 0; i < f.size(); i++) h[i] = sycl::half(f[i]);
        return h;
    };
    auto hq16 = cvt(hq), hk16 = cvt(hk), hv16 = cvt(hv);
    auto hg16 = cvt(hg), hb16  = cvt(hbeta);
    std::vector<sycl::half> hs16(s_n, sycl::half(0.0f));

    auto dq   = malloc_device<sycl::half>(qkv_n, q);
    auto dk   = malloc_device<sycl::half>(qkv_n, q);
    auto dv   = malloc_device<sycl::half>(qkv_n, q);
    auto dg   = malloc_device<sycl::half>(gb_n,  q);
    auto db   = malloc_device<sycl::half>(gb_n,  q);
    auto ds   = malloc_device<sycl::half>(s_n,   q);
    auto dout = malloc_device<sycl::half>(qkv_n, q);

    q.memcpy(dq, hq16.data(), qkv_n*2).wait();
    q.memcpy(dk, hk16.data(), qkv_n*2).wait();
    q.memcpy(dv, hv16.data(), qkv_n*2).wait();
    q.memcpy(dg, hg16.data(), gb_n*2).wait();
    q.memcpy(db, hb16.data(),  gb_n*2).wait();
    q.memcpy(ds, hs16.data(), s_n*2).wait();

    // Correctness: threads=8, PRE_FETCH_DPT=1, PRE_FETCH_CNT=4
    esimd_gated_delta_rule_kernel<float, sycl::half, false, 8, 1, 4>(
        (uint8_t*)dq, (uint8_t*)dk, (uint8_t*)dv, (uint8_t*)dg, (uint8_t*)db,
        (uint8_t*)ds, (uint8_t*)dout,
        H, D, T_test, B, scale, /*eps=*/1e-5f, q);
    q.wait();

    std::vector<sycl::half> ho_gpu(qkv_n);
    q.memcpy(ho_gpu.data(), dout, qkv_n*2).wait();
    bool ok = verify(ho_gpu, ho, (int)qkv_n);
    std::cout << (ok ? "  PASSED" : "  FAILED") << "\n";
    free(dq,q); free(dk,q); free(dv,q); free(dg,q); free(db,q); free(ds,q); free(dout,q);
    if (!ok) { std::cout << "Aborting benchmark due to correctness failure.\n"; return 1; }

    // ---- Benchmarks ----
    // threads=8: v_head_dim_per_t=16, WGs=B×H×1=32, total=256 work-items
    // PRE_FETCH_DPT=1, PRE_FETCH_CNT=4: threads 0-3 each prefetch s+1+tid step,
    //   covering 4 future timesteps every 4 iterations; fence every 8 steps.

    const float eps = 1e-5f;

    std::cout << "\n--- Config NEW: 8 threads, PRE_FETCH_DPT=1, PRE_FETCH_CNT=4 ---\n";
    benchmark(q, B, 8192,  H, D, scale, eps, "8K  [8t, DPT=1, CNT=4]",
        [](auto...a){ esimd_gated_delta_rule_kernel<float,sycl::half,false,8,1,4>(a...); });
    benchmark(q, B, 16384, H, D, scale, eps, "16K [8t, DPT=1, CNT=4]",
        [](auto...a){ esimd_gated_delta_rule_kernel<float,sycl::half,false,8,1,4>(a...); });

    std::cout << "\n--- Config REF: 32 threads, no prefetch (barrier every step) ---\n";
    benchmark(q, B, 8192,  H, D, scale, eps, "8K  [32t, no-prefetch]",
        [](auto...a){ esimd_gated_delta_rule_kernel<float,sycl::half,false,32,0,1>(a...); });
    benchmark(q, B, 16384, H, D, scale, eps, "16K [32t, no-prefetch]",
        [](auto...a){ esimd_gated_delta_rule_kernel<float,sycl::half,false,32,0,1>(a...); });

    std::cout << "\n--- Config PF4: 32 threads, PRE_FETCH_DPT=4, PRE_FETCH_CNT=4 ---\n";
    benchmark(q, B, 8192,  H, D, scale, eps, "8K  [32t, DPT=4, CNT=4]",
        [](auto...a){ esimd_gated_delta_rule_kernel<float,sycl::half,false,32,4,4>(a...); });
    benchmark(q, B, 16384, H, D, scale, eps, "16K [32t, DPT=4, CNT=4]",
        [](auto...a){ esimd_gated_delta_rule_kernel<float,sycl::half,false,32,4,4>(a...); });

    std::cout << "\n=== Summary ===\n";
    std::cout << "GLA v2 Config A:     88.5 GB/s  (17.0%),  3.04ms  T=8192\n";
    std::cout << "GDN roofline:        BW-limit=0.52ms, Compute-limit=1.78ms (28D² units)\n";
    std::cout << "Target:              30% of 520 GB/s = 156 GB/s\n";
    std::cout << "\nNote: threads=8 → v_per_thread=16 → 16×128×4=8KB state/thread (= full doubleGRF)\n";
    std::cout << "      32 WGs × 8t = 256 work-items = 25% occupancy (vs 100% for threads=32)\n";
    return 0;
}
