// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Platform bandwidth probe — simple copy kernel on large buffers to measure
// the achievable DRAM bandwidth on the current platform (BMG B70 / Arc Pro
// B70 dGPU; originally written for the PTL Arc B390 iGPU).
//
// Methodology:
//   - Copy: dst[i] = src[i]  (2 × buffer_size bytes of DRAM traffic per iter)
//   - 32 different (src,dst) pairs rotated per iteration (cold DRAM, no L3 hit)
//   - Buffer sizes: 4 MB, 32 MB, 128 MB, 256 MB (all should spill L3)
//   - Report GB/s and % of the 130 GB/s nominal peak
//
// If the numbers come in much lower than 130 GB/s (e.g. ~95 GB/s), that IS
// the real ceiling for BW-bound kernels on this platform; claiming 100 %+
// for Q4_0 GEMV would just mean the nominal figure is wrong.
//
// Build:  icpx bw_probe.cpp -o bw_probe.exe -fsycl -O2
// Run:    ./bw_probe.exe

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

static constexpr double PTL_PEAK_GBS = 130.0;
static constexpr int    N_COPIES     = 32;
static constexpr int    WARMUP       = 5;
static constexpr int    NUM_ITER     = 40;

// Plain SYCL copy kernel (scalar, one float per work-item)
struct CopyScalar {
    const float* src; float* dst;
    void operator()(id<1> i) const { dst[i[0]] = src[i[0]]; }
};

// ESIMD copy kernel — wide block_load/block_store (512 floats = 2 KB per thread)
struct CopyEsimd512 {
    const float* src; float* dst;
    void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
        const int base = (int)idx[0] * 512;
        simd<float, 512> v;
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            v.select<64, 1>(c * 64) = block_load<float, 64>(src + base + c * 64);
        }
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            block_store<float, 64>(dst + base + c * 64, v.select<64, 1>(c * 64));
        }
    }
};

// ESIMD copy with stride — only READ, no store (measure pure read BW)
struct ReadOnly512 {
    const float* src; float* sink;
    void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
        const int base = (int)idx[0] * 512;
        simd<float, 512> v;
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            v.select<64, 1>(c * 64) = block_load<float, 64>(src + base + c * 64);
        }
        // Store guard must depend on acc in EVERY thread: an `idx == 0` guard
        // lets the compiler sink the loads into that branch (DCE'd reads,
        // ~24x bogus BW on B70/icpx 2026.1). Never true for [-1,1] data.
        float acc = reduce<float>(v, std::plus<>());
        if (acc > 1e30f) sink[0] = acc;
    }
};

template<typename KernFactory>
double bench(queue& q, int global_size, KernFactory make_kern) {
    for (int i = 0; i < WARMUP; i++) {
        q.submit([&](handler& h) {
            h.parallel_for(range<1>(global_size), make_kern(i));
        }).wait();
    }
    std::vector<double> times;
    for (int i = 0; i < NUM_ITER; i++) {
        auto ev = q.submit([&](handler& h) {
            h.parallel_for(range<1>(global_size), make_kern(i));
        });
        ev.wait();
        auto t0 = ev.template get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = ev.template get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1 - t0) / 1e6);
    }
    std::sort(times.begin(), times.end());
    // Median indexed by the vector's own size (== NUM_ITER), not a constant.
    return times.empty() ? 0.0 : times[times.size() / 2];
}

// Running minimum across every reported BW number in this run -- the input
// check pipeline treats the single slowest measurement as "current HW
// bandwidth" (conservative, no assumption that any one access pattern is
// representative).
static double g_min_bw_gbs = 1e18;
static double g_sustained_bw_gbs = 0.0;  // 256MB READ-ONLY steady-state pass, not the conservative all-sizes min

void note_bw(double bw) {
    if (bw < g_min_bw_gbs) g_min_bw_gbs = bw;
}

void report(const char* tag, double ms, size_t bytes_moved) {
    double bw = (bytes_moved / 1e9) / (ms / 1000.0);
    note_bw(bw);
    const std::ios_base::fmtflags saved_flags = std::cout.flags();
    const std::streamsize saved_prec = std::cout.precision();
    std::cout << "  " << std::setw(34) << std::left << tag << std::right
              << " : " << std::setw(7) << std::fixed << std::setprecision(3) << ms << " ms  "
              << std::setw(6) << std::setprecision(1) << bw << " GB/s  ("
              << std::setw(5) << std::setprecision(1) << (bw / PTL_PEAK_GBS * 100) << "%)\n";
    std::cout.flags(saved_flags);
    std::cout.precision(saved_prec);
}

static int run_probe() {
    property_list props{property::queue::enable_profiling()};
    queue q(gpu_selector_v, props);
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";
    std::cout << "Nominal peak: " << PTL_PEAK_GBS << " GB/s\n";
    std::cout << "Methodology: " << N_COPIES << " buffer pairs rotated per iter "
              << "(cold DRAM, no L3 hit); median of " << NUM_ITER << " iters.\n\n";

    const std::vector<size_t> sizes_mb = {4, 16, 32, 128, 256};

    for (size_t mb : sizes_mb) {
        size_t n = (mb * 1024ULL * 1024ULL) / sizeof(float);
        // Round n to multiple of 512 for ESIMD kernel.
        n = (n / 512) * 512;
        if (n == 0) continue;  // never index empty buffers
        size_t bytes = n * sizeof(float);
        std::cout << "=== Buffer size: " << mb << " MB (" << n << " floats per buffer) ===\n";

        // Allocate N_COPIES src/dst pairs, fill src with random (incompressible)
        // data via host→device memcpy. Simple memset gives compressible patterns
        // that Intel GPU memory compression serves from metadata at >>DRAM speed
        // (we saw 512 GB/s, ~4× nominal — clear giveaway).
        std::vector<float*> srcs(N_COPIES), dsts(N_COPIES);
        std::vector<float>  host_buf(n);
        {
            std::mt19937 gen(0xDEADBEEF);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto& v : host_buf) v = dist(gen);
        }
        bool alloc_ok = true;
        for (int c = 0; c < N_COPIES; c++) {
            srcs[c] = malloc_device<float>(n, q);
            dsts[c] = malloc_device<float>(n, q);
            if (!srcs[c] || !dsts[c]) { alloc_ok = false; break; }
            // Vary seed per copy so each src holds different random data.
            std::mt19937 gen(0xDEADBEEF + c);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto& v : host_buf) v = dist(gen);
            q.memcpy(srcs[c], host_buf.data(), bytes).wait();
            // dst: write random once so it's non-compressible when we overwrite.
            for (auto& v : host_buf) v = dist(gen);
            q.memcpy(dsts[c], host_buf.data(), bytes).wait();
        }
        if (!alloc_ok) {
            std::cout << "  (allocation failed — skipping this size)\n\n";
            for (int c = 0; c < N_COPIES; c++) {
                if (srcs[c]) free(srcs[c], q);
                if (dsts[c]) free(dsts[c], q);
            }
            continue;
        }

        // 1) memcpy via sycl::queue::memcpy (Level Zero USM copy engine)
        {
            for (int i = 0; i < WARMUP; i++) {
                q.memcpy(dsts[i % N_COPIES], srcs[i % N_COPIES], bytes).wait();
            }
            std::vector<double> times;
            for (int i = 0; i < NUM_ITER; i++) {
                auto ev = q.memcpy(dsts[i % N_COPIES], srcs[i % N_COPIES], bytes);
                ev.wait();
                auto t0 = ev.template get_profiling_info<sycl::info::event_profiling::command_start>();
                auto t1 = ev.template get_profiling_info<sycl::info::event_profiling::command_end>();
                times.push_back((t1 - t0) / 1e6);
            }
            std::sort(times.begin(), times.end());
            double ms = times.empty() ? 0.0 : times[times.size() / 2];
            // memcpy moves `bytes` from src and writes `bytes` to dst
            report("queue::memcpy", ms, 2 * bytes);
        }

        // 2) Scalar kernel copy
        {
            double ms = bench(q, (int)n, [&](int i) {
                return CopyScalar{srcs[i % N_COPIES], dsts[i % N_COPIES]};
            });
            report("SYCL scalar copy (1 elem/thr)", ms, 2 * bytes);
        }

        // 3) ESIMD wide block-copy, 512 floats/thread
        {
            int global_size = (int)(n / 512);
            double ms = bench(q, global_size, [&](int i) {
                return CopyEsimd512{srcs[i % N_COPIES], dsts[i % N_COPIES]};
            });
            report("ESIMD 512-float block copy", ms, 2 * bytes);
        }

        // 4) Read-only (no store) — gives true peak read BW
        {
            int global_size = (int)(n / 512);
            double ms = bench(q, global_size, [&](int i) {
                return ReadOnly512{srcs[i % N_COPIES], dsts[i % N_COPIES]};
            });
            report("ESIMD 512-float READ-ONLY", ms, bytes);   // only READ
        }

        std::cout << "\n";
        for (int c = 0; c < N_COPIES; c++) {
            free(srcs[c], q); free(dsts[c], q);
        }
    }

    // ===== SUSTAINED calibration pass (for membw.py validation) =====
    // Runs 256MB READ-ONLY continuously for 5 seconds so membw.py's 1s
    // sampling windows are fully saturated. Use `membw.py --duration 10`
    // in parallel to cross-validate DRAM BW readings.
    {
        const size_t mb = 256;
        const size_t n = (mb * 1024ULL * 1024ULL) / sizeof(float) / 512 * 512;
        const size_t bytes = n * sizeof(float);
        const int global_size = (int)(n / 512);
        const int SUSTAINED_SECS = 5;

        std::cout << "=== SUSTAINED calibration: 256 MB READ-ONLY for "
                  << SUSTAINED_SECS << "s ===\n";
        std::cout << "  (" << N_COPIES << " buffer pairs, "
                  << N_COPIES * mb << " MB total footprint, L3 cold)\n";

        std::vector<float*> srcs(N_COPIES), sinks(N_COPIES);
        std::vector<float> host_buf(n);
        std::mt19937 gen(0xCAFEBABE);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : host_buf) v = dist(gen);
        for (int c = 0; c < N_COPIES; c++) {
            srcs[c] = malloc_device<float>(n, q);
            sinks[c] = malloc_device<float>(1, q);
            if (!srcs[c] || !sinks[c]) {
                std::cerr << "sustained pass: device allocation failed\n";
                for (int k = 0; k <= c; k++) {
                    if (srcs[k]) free(srcs[k], q);
                    if (sinks[k]) free(sinks[k], q);
                }
                return 1;
            }
            for (auto& v : host_buf) v = dist(gen);
            q.memcpy(srcs[c], host_buf.data(), bytes).wait();
        }

        // Warmup
        for (int i = 0; i < 10; i++) {
            q.submit([&](handler& h) {
                h.parallel_for(range<1>(global_size),
                    ReadOnly512{srcs[i % N_COPIES], sinks[i % N_COPIES]});
            }).wait();
        }

        // Sustained loop
        auto wall0 = std::chrono::steady_clock::now();
        int iters = 0;
        double total_bytes = 0;
        while (true) {
            auto ev = q.submit([&](handler& h) {
                h.parallel_for(range<1>(global_size),
                    ReadOnly512{srcs[iters % N_COPIES], sinks[iters % N_COPIES]});
            });
            ev.wait();
            iters++;
            total_bytes += bytes;
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - wall0).count();
            if (elapsed >= SUSTAINED_SECS) {
                double bw = total_bytes / elapsed / 1e9;
                const std::ios_base::fmtflags sus_flags = std::cout.flags();
                const std::streamsize sus_prec = std::cout.precision();
                note_bw(bw);
                g_sustained_bw_gbs = bw;
                std::cout << "  " << iters << " iters in " << std::fixed
                          << std::setprecision(1) << elapsed << "s = "
                          << std::setprecision(1) << bw << " GB/s READ\n";
                std::cout.flags(sus_flags);
                std::cout.precision(sus_prec);
                std::cout << "  -> Use this with membw.py to validate IMC counter calibration\n";
                break;
            }
        }
        std::cout << "\n";
        for (int c = 0; c < N_COPIES; c++) {
            free(srcs[c], q); free(sinks[c], q);
        }
    }

    std::cout << "BW_PROBE_MIN_GBPS=" << std::fixed << std::setprecision(3) << g_min_bw_gbs << "\n";
    std::cout << "BW_PROBE_SUSTAINED_GBPS=" << std::fixed << std::setprecision(3) << g_sustained_bw_gbs << "\n";
    return 0;
}

int main() {
    try {
        return run_probe();
    } catch (const std::exception& e) {
        std::cerr << "bw_probe: error: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "bw_probe: unknown error\n";
        return 1;
    }
}
