// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// XMX (DPAS) compute probe for Intel Xe2/Xe3 dGPU/iGPU targets -- originally
// written for PTL-H 12XE Arc B390, now canonical on BMG B70 (Arc Pro B70,
// Xe2). Run at the SKILL.md-documented locked clock.
//
// Methodology:
//   - Every thread runs a runtime-bounded loop of FOUR independent
//     xmx::dpas<SD=8,RC=8,T=float,CT=float,BT=half,AT=half> calls per
//     iteration (FP16 inputs, FLOAT accumulator per spec), each accumulating
//     into its OWN 8x16 accumulator (acc0..acc3). The 4 chains per thread
//     are the standard GEMM k-loop pattern (multiple output tiles per
//     thread). This matters: a single same-accumulator chain issues only
//     ~1 DPAS per ~21-22 engine cycles (~71% of the engine rate), while
//     4 independent chains sustain ~1 DPAS per ~17.6 cycles -- within ~10%
//     of the Xe2 engine's paper rate (1 per 16 cycles). The old
//     single-chain version read ~121.6 TFLOPS @2600; that figure was
//     issue-limited, not a hardware limit (measured 2026-08-18).
//   - a_tile/b_tile are re-loaded each iteration from a tiny device buffer
//     via pointer indirection, and the loop bound is itself read from a
//     device pointer at kernel entry -- both defeat compile-time constant
//     folding / dead-code elimination of the repeated DPAS calls. acc0 is
//     written to a per-thread output sink at the end to defeat DCE of the
//     whole loop.
//   - Launches are LONG (~0.4 s each, 1e6 iterations): short (~10 ms)
//     launches read ~136 TFLOPS while sustained runs settle at ~155 TFLOPS
//     on this SKU -- the power controller needs ~100-400 ms to stabilize
//     under full DPAS load even at a locked clock. The probe reports the
//     sustained engine rate, which is what a roofline wants.
//   - Uses enough threads to fill all XE cores (device EU count * 16
//     oversubscription -- EU count read at runtime via max_compute_units,
//     which on Intel GPUs equals the EU count; the old PTL-only build
//     hardcoded XE_CORE_NUM=12 x 8 threads = the same 96 EU x 16 rule).
//
// Measured-vs-spec (BMG B70, 2026-08-18, Windows driver):
//   - Official Arc Pro B70 paper spec (2800 MHz boost): FP16 XMX 183.5
//     TFLOPS, INT8 367 TOPS.
//   - The 2800 MHz "pin" (set_frequency_range 2800 2800) does NOT hold under
//     saturated DPAS load: live CurrentResolvedFrequency readback during a
//     full-tilt run reads 2400-2500 MHz (power-limited), so the 183.5 paper
//     figure is unreachable in practice.
//   - Measured at the locked 2600 MHz operating point (which DOES hold under
//     load): ~155 TFLOPS sustained with a 4-chain kernel (measured 154.9),
//     i.e. the engine runs ~91% of its paper per-cycle rate (1 DPAS per
//     ~17.6 cycles vs 1/16).
//
// CHAINS retuned 4->8 (2026-09-08, Linux box, driver 25.44.36015.5 / IGC
// 2.22.2 -- a different, newer driver stack than the Windows measurement
// above): 4 chains on THIS driver only reached ~130 TFLOPS (issue-limited,
// same symptom the original single-chain Windows version had at 121.6
// TFLOPS) -- caught because a real sycl-tla dense GEMM kernel measured
// 147.5 TFLOPS on this same box, i.e. *higher* than the "roofline" the
// 4-chain probe reported, which is a physical impossibility and the tell
// that the probe itself was under-measuring, not that the GEMM kernel was
// superhuman. 8 chains reached ~155-157 TFLOPS (matching the Windows
// figure almost exactly); 16 chains regressed to ~80 TFLOPS from register
// spill (IGC reported "Spill memory used = 4224 bytes"). This confirms
// 8 is the right chain count for this driver's DPAS issue latency, not a
// universal constant -- if this probe is ever run on yet another
// driver/compiler stack, re-verify chain count against an independent
// high-throughput kernel (e.g. a validated dense GEMM) before trusting the
// probe's own number as a ceiling, exactly as was done here.
//
// NOTE: this file used to also carry a plain-ESIMD-FMA "XVE ALU" cross-check
// kernel as a secondary sanity check against clpeak. It consistently read
// ~1.5-1.6x higher than clpeak's genuine XVE number, and the cause was
// confirmed (not just theorized): giving it independent accumulator chains
// over its own repeated same-address load pushed the reading past this
// file's own XMX number -- physically impossible for plain ALU FMA, i.e. a
// compiler-optimization artifact of the trivial repeated-load
// microbenchmark pattern, not real hardware throughput. xmx::dpas does not
// have this problem (DPAS is a fixed-function instruction the compiler
// can't partially fold this way), which is why the XMX reading is
// trustworthy. Per that finding, XVE throughput is measured via clpeak's
// "Half-precision compute (GFLOPS)" number exclusively -- this file no
// longer attempts its own XVE measurement.
//
// One DPAS call (RC=8, SD=8, FP16, Usage-1 M=8 N=16 K=16) = 2*8*16*16 = 4096
// FLOPs, per Xe2 DPAS convention (skills/kernel/.../dpas-operand-patterns).
//
// Build:  icpx xmx_probe.cpp -o xmx_probe.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg" -O2
// Run:    ./xmx_probe.exe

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
using namespace sycl::ext::intel::esimd::xmx;

static constexpr int    FALLBACK_EU_NUM = 512;  // BMG B70 (Arc Pro B70), if runtime query fails
static constexpr int    THREADS_PER_EU  = 16;    // oversubscription factor (8-thread occupancy floor x2)
static constexpr int    WARMUP          = 5;
static constexpr int NUM_ITER         = 10;
static constexpr int    CHAINS          = 8;     // independent accumulator chains per thread (GEMM k-loop pattern) -- 8 needed on this driver stack to hide DPAS latency, see note above (4 under-measures, 16 spills)
static constexpr int DPAS_REPEATS     = 1000000; // ~0.4 s launches -- long enough for the power controller to stabilize
static constexpr double FLOPS_PER_DPAS = 2.0 * 8 * 16 * 16; // M*N*K, Usage-1 shape

struct XmxProbeKernel {
    const sycl::half* a_src;   // [8*16]  tiny tile, defeats constant folding
    const sycl::half* b_src;   // [16*16] VNNI-packed tile
    const int*         n_iters_ptr;
    float*             out;    // per-thread sink, defeats DCE

    void operator()(id<1> idx) const SYCL_ESIMD_KERNEL {
        int n_iters = *n_iters_ptr;   // runtime value -- loop bound not foldable
        simd<float, 8 * 16> acc0(0.f), acc1(0.f), acc2(0.f), acc3(0.f);
        simd<float, 8 * 16> acc4(0.f), acc5(0.f), acc6(0.f), acc7(0.f);
        #pragma nounroll
        for (int i = 0; i < n_iters; i++) {
            simd<sycl::half, 8 * 16> a_tile;
            a_tile.copy_from(a_src);
            simd<sycl::half, 16 * 16> b_tile;
            b_tile.copy_from(b_src);
            acc0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc0, b_tile, a_tile);
            acc1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc1, b_tile, a_tile);
            acc2 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc2, b_tile, a_tile);
            acc3 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc3, b_tile, a_tile);
            acc4 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc4, b_tile, a_tile);
            acc5 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc5, b_tile, a_tile);
            acc6 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc6, b_tile, a_tile);
            acc7 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                acc7, b_tile, a_tile);
        }
        out[idx[0]] = acc0[0] + acc1[0] + acc2[0] + acc3[0]
                    + acc4[0] + acc5[0] + acc6[0] + acc7[0];
    }
};

template<typename Kernel>
double bench(queue& q, int global_size, Kernel kern) {
    for (int i = 0; i < WARMUP; i++) {
        q.submit([&](handler& h) { h.parallel_for(range<1>(global_size), kern); }).wait();
    }
    std::vector<double> times;
    for (int i = 0; i < NUM_ITER; i++) {
        auto ev = q.submit([&](handler& h) { h.parallel_for(range<1>(global_size), kern); });
        ev.wait();
        auto t0 = ev.template get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = ev.template get_profiling_info<sycl::info::event_profiling::command_end>();
        times.push_back((t1 - t0) / 1e6);
    }
    std::sort(times.begin(), times.end());
    return times[NUM_ITER / 2];
}

int main() {
    property_list props{property::queue::enable_profiling()};
    queue q(gpu_selector_v, props);
    int eu_num = q.get_device().get_info<sycl::info::device::max_compute_units>();
    if (eu_num <= 0) eu_num = FALLBACK_EU_NUM;
    int global_threads = eu_num * THREADS_PER_EU; // oversubscribed
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";
    std::cout << "Global threads: " << global_threads
              << "  (eu_num=" << eu_num << " x " << THREADS_PER_EU << " oversubscribe)\n\n";

    // Tiny device-resident tiles, filled with small random values so the
    // compiler cannot know their contents at compile time.
    std::mt19937 gen(0xA11CE);
    std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

    auto* a_src = malloc_device<sycl::half>(8 * 16, q);
    auto* b_src = malloc_device<sycl::half>(16 * 16, q);
    auto* n_iters_dpas = malloc_device<int>(1, q);
    auto* out          = malloc_device<float>(global_threads, q);
    {
        std::vector<sycl::half> h(16 * 16);
        for (auto& v : h) v = sycl::half(dist(gen));
        q.memcpy(a_src, h.data(), 8 * 16 * sizeof(sycl::half)).wait();
        q.memcpy(b_src, h.data(), 16 * 16 * sizeof(sycl::half)).wait();
    }
    int dpas_repeats_val = DPAS_REPEATS;
    q.memcpy(n_iters_dpas, &dpas_repeats_val, sizeof(int)).wait();

    // ===== XMX (DPAS) probe =====
    double xmx_ms = bench(q, global_threads,
        XmxProbeKernel{a_src, b_src, n_iters_dpas, out});
    double xmx_total_flops = (double)global_threads * DPAS_REPEATS * CHAINS * FLOPS_PER_DPAS;
    double xmx_tflops = xmx_total_flops / (xmx_ms / 1000.0) / 1e12;
    std::cout << "XMX (DPAS FP16->FP32 acc, " << CHAINS << " chains/thread): "
              << std::fixed << std::setprecision(3)
              << xmx_ms << " ms, " << std::setprecision(2) << xmx_tflops << " TFLOPS\n";

    std::cout << "\nXMX_PROBE_TFLOPS=" << std::fixed << std::setprecision(3) << xmx_tflops << "\n";

    free(a_src, q); free(b_src, q);
    free(n_iters_dpas, q); free(out, q);
    return 0;
}
