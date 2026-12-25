// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// On-chip cache capacity probe (B70 / BMG-G31, but platform-generic).
//
// Why this exists: every cache-residency-sensitive measurement in this repo
// (golden-ULT ULT_SWEEP_COPIES sizing, solution-owned intermediate-buffer
// rotation N) keys off an L3/L2 capacity constant that the HW skill carried
// as an UNMEASURED guess ("~8-16 MB, general Xe2 BMG figure"). A real
// Design-Loop run measured a memory-bound kernel at 453% of the DRAM
// roofline even WITH N=2 rotation of ~46 MB copies -- physically impossible
// from DRAM (587 GB/s) and only explicable if the real cache is far bigger
// than the guess. clinfo reports 24 MiB; driver-reported values are not
// proof. This probe MEASURES the capacity the same way this repo measured
// XMX peak and DRAM BW (tools/xmx_probe, tools/bw_probe): directly, on this
// box, at the locked benchmark clock.
//
// Methodology (reads via the proven bw_probe ESIMD pattern -- 512
// floats/work-item block loads, reduce to defeat DCE; incompressible random
// fill to avoid the memory-compression artifact bw_probe documented):
//
//   single   : ONE read pass over a buffer of size S, median of 30 timed
//              launches. S << C stays cache-resident (multi-TB/s); S >> C
//              streams from DRAM (~587 GB/s). The knee brackets C. Sizes
//              below ~8 MB include ~3-5 us of per-launch overhead (deflates
//              those readings) -- treat them as lower bounds; the knee
//              itself sits well above that region.
//   pingpong : continuous A,B,A,B,... alternation over TWO buffers of size
//              S -- the exact steady-state pattern an N=2 rotation
//              produces. If copy A survives one intervening pass over copy
//              B, the reading stays cache-fast; that is the DIRECT test of
//              whether an N=2 rotation can defeat residency at size S.
//   rr4      : continuous round-robin over FOUR buffers of size S (N=4
//              rotation). Should read DRAM-speed for any plausible C.
//
// Machine-parseable lines: CACHE_PROBE mode=<single|pingpong|rr4>
//   size_mb=<S> gbs=<GB/s>
// Summary: CACHE_PROBE_KNEE cache_bw_gbs=<..> dram_bw_gbs=<..>
//   single_transition_mb=<lo>-<hi>
//
// Build: bash build.sh   (icpx, -device bmg, same recipe as bw_probe)
// Run:   ./cache_probe.exe          (lock the benchmark clock first:
//        tools/lock_freq.sh 2600    L2 BW scales with core clock; DRAM does
//        ... ./cache_probe.exe      not -- restore afterward)

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

static constexpr int WARMUP_PASSES = 4;
static constexpr int NUM_TIMED     = 30;   // timed passes per config, median taken

// Same proven read pattern as tools/bw_probe.cpp's ReadOnly512. One launch =
// one full read pass over the buffer (each work-item reads its own 512-float
// unit once) -- no repeated reads inside a launch, so no LICM/CSE can fold
// the traffic away, and no multi-launch windowing for host-enqueue overhead
// to pollute.
struct ReadOnly512 {
    const float* src; float* sink;
    void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
        const int base = (int)idx[0] * 512;
        simd<float, 512> v;
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            v.select<64, 1>(c * 64) = block_load<float, 64>(src + base + c * 64);
        }
        // Store guard must depend on acc in EVERY thread (same fix as
        // bw_probe.cpp): the old `idx == 0` guard let IGC 2.40 (B65 box,
        // icpx 2026.1, 2026-11-04) drop the loads of all other work-items --
        // 256 MB read at ~13 TB/s, no knee. With this guard the same box
        // reads ~600 GB/s at 256 MB (matches bw_probe). Never true for the
        // [-1e9, 1e9] fill (|sum of 512| <= ~5e11).
        float acc = reduce<float>(v, std::plus<>());
        if (acc > 1e30f) sink[0] = acc;
    }
};

// Median per-pass time (ms) over a continuous sequence of passes whose
// buffer for pass i is pick(i). The sequence is uninterrupted (one warmup
// stretch, one timed stretch) so steady-state cache effects carry across.
template <typename PickFn>
double bench_passes(queue& q, size_t chunks, float* sink, PickFn pick) {
    for (int i = 0; i < WARMUP_PASSES; i++)
        q.submit([&](handler& h) {
            h.parallel_for(range<1>(chunks), ReadOnly512{pick(i), sink});
        }).wait();
    std::vector<double> times;
    for (int i = 0; i < NUM_TIMED; i++) {
        auto ev = q.submit([&](handler& h) {
            h.parallel_for(range<1>(chunks), ReadOnly512{pick(i), sink});
        });
        ev.wait();
        auto t0 = ev.template get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = ev.template get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1 - t0) / 1e6);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static float* make_random_buffer(queue& q, size_t n) {
    float* p = sycl::malloc_device<float>(n, q);
    std::vector<float> host(n);
    std::mt19937 gen(0xCA00E + (unsigned)(size_t)p);
    std::uniform_real_distribution<float> dist(-1e9f, 1e9f);
    for (auto& v : host) v = dist(gen);
    q.memcpy(p, host.data(), n * sizeof(float)).wait();
    return p;
}

static void report(const char* mode, double size_mb, double ms, double bytes) {
    double bw = (bytes / 1e9) / (ms / 1000.0);
    std::cout << "CACHE_PROBE mode=" << mode << " size_mb=" << size_mb
              << " gbs=" << std::fixed << std::setprecision(1) << bw << "\n";
    std::cout << "  " << std::setw(26) << std::left
              << (std::string(mode) + " " + std::to_string((int)size_mb) + " MB")
              << std::right << " : " << std::setw(8) << std::setprecision(4) << ms
              << " ms/pass  " << std::setw(7) << std::setprecision(1) << bw << " GB/s\n";
}

int main() {
    property_list props{property::queue::enable_profiling()};
    queue q(gpu_selector_v, props);
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";
    std::cout << "clinfo-reported global cache size: "
              << q.get_device().get_info<sycl::info::device::global_mem_cache_size>()
              << " bytes (driver claim -- this probe measures the real thing)\n\n";

    float* sink = sycl::malloc_device<float>(1, q);

    // ---- 1. single-buffer sweep (classic knee) -------------------------------
    const std::vector<double> single_mb = {4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128, 256};
    std::cout << "=== single-buffer pass sweep (knee brackets capacity) ===\n";
    std::vector<std::pair<double, double>> single_results;  // (mb, gbs)
    for (double mb : single_mb) {
        size_t n = (size_t)(mb * 1024.0 * 1024.0) / sizeof(float);
        n = (n / 512) * 512;
        float* src = make_random_buffer(q, n);
        double ms = bench_passes(q, n / 512, sink, [&](int){ return src; });
        double bytes = (double)n * sizeof(float);
        report("single", (double)bytes / (1024.0 * 1024.0), ms, bytes);
        single_results.emplace_back((double)bytes / (1024.0 * 1024.0),
                                    (bytes / 1e9) / (ms / 1000.0));
        sycl::free(src, q);
    }

    // Knee heuristics: peak cache BW (best small-size reading) and DRAM BW
    // (largest sizes), transition = where BW crosses their midpoint.
    double bw_small = 0.0, bw_dram = 1e18;
    for (auto& [mb, gbs] : single_results) {
        if (mb <= 12) bw_small = std::max(bw_small, gbs);
        if (mb >= 128) bw_dram = std::min(bw_dram, gbs);
    }
    double mid = 0.5 * (bw_small + bw_dram);
    double lo = -1, hi = -1;
    for (size_t i = 1; i < single_results.size(); i++) {
        double prev = single_results[i - 1].second, cur = single_results[i].second;
        if (prev >= mid && cur < mid && lo < 0) lo = single_results[i - 1].first;
        if (lo >= 0 && cur < 1.25 * bw_dram && hi < 0) hi = single_results[i].first;
    }
    std::cout << "CACHE_PROBE_KNEE cache_bw_gbs=" << bw_small
              << " dram_bw_gbs=" << bw_dram
              << " single_transition_mb=" << lo << "-" << hi << "\n\n";

    // ---- 2. ping-pong (N=2 rotation) -- the direct test of the anomaly -------
    const std::vector<double> pp_mb = {16, 24, 32, 46, 64};
    std::cout << "=== ping-pong A,B,A,B... (models N=2 rotation; fast => S survives) ===\n";
    for (double mb : pp_mb) {
        size_t n = (size_t)(mb * 1024.0 * 1024.0) / sizeof(float);
        n = (n / 512) * 512;
        float* A = make_random_buffer(q, n);
        float* B = make_random_buffer(q, n);
        double ms = bench_passes(q, n / 512, sink, [&](int i){ return (i & 1) ? B : A; });
        double bytes = (double)n * sizeof(float);
        report("pingpong", (double)bytes / (1024.0 * 1024.0), ms, bytes);
        sycl::free(A, q); sycl::free(B, q);
    }

    // ---- 3. round-robin N=4 at the kernel's actual per-copy size -------------
    {
        std::cout << "=== round-robin over 4 copies, 46 MB each (proposed N=4 rotation) ===\n";
        size_t n = (size_t)(46.0 * 1024.0 * 1024.0) / sizeof(float);
        n = (n / 512) * 512;
        std::vector<float*> bufs;
        for (int k = 0; k < 4; k++) bufs.push_back(make_random_buffer(q, n));
        double ms = bench_passes(q, n / 512, sink, [&](int i){ return bufs[i & 3]; });
        double bytes = (double)n * sizeof(float);
        report("rr4", (double)bytes / (1024.0 * 1024.0), ms, bytes);
        for (float* p : bufs) sycl::free(p, q);
    }

    sycl::free(sink, q);
    std::cout << "\nInterpretation: single-sweep transition brackets the real cache\n"
              << "capacity; pingpong fast at size S => an N=2 rotation of S-sized copies\n"
              << "CANNOT defeat residency (copy survives one intervening pass).\n";
    return 0;
}
