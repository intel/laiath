// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// bench_common.hpp -- shared helpers for the ESIMD template harnesses.
//
// * in-order queue with enable_profiling
// * timing: warmup 10, median of NRUNS (>=50) device times (command_start/command_end)
// * DRAM-honest rotation: when one problem's working set (inputs+outputs) is below
//   96 MB, allocate several independent copies and rotate through them so every
//   timed launch reads data that is not resident in the 32 MB L3.
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace bench {

constexpr int    WARMUP     = 10;
constexpr int    NRUNS      = 100;               // >= 50 timed runs
constexpr size_t ROTATE_MIN = 96ull << 20;       // rotate when working set < 96 MB
constexpr size_t ROTATE_TGT = 256ull << 20;      // aim for >= 256 MB of total rotated data

inline sycl::queue make_queue() {
    sycl::queue q(sycl::gpu_selector_v,
                  sycl::property_list{sycl::property::queue::in_order(),
                                      sycl::property::queue::enable_profiling()});
    auto d = q.get_device();
    std::printf("DEVICE %s | max_compute_units=%u | max_wg=%zu | global_mem=%.1f GB\n",
                d.get_info<sycl::info::device::name>().c_str(),
                d.get_info<sycl::info::device::max_compute_units>(),
                d.get_info<sycl::info::device::max_work_group_size>(),
                d.get_info<sycl::info::device::global_mem_size>() / 1e9);
    return q;
}

// Number of buffer copies to rotate through for a working set of `ws` bytes.
// >= 3 copies when ws < 96 MB; more copies (up to one per launch) for tiny sets so
// the rotated total reaches ~256 MB.  >= 96 MB: a single copy already streams DRAM.
inline int num_copies(size_t ws) {
    if (ws >= ROTATE_MIN) return 1;
    size_t n = (ROTATE_TGT + ws - 1) / std::max<size_t>(ws, 1);
    n = std::max<size_t>(n, 3);
    n = std::min<size_t>(n, (size_t)(WARMUP + NRUNS));
    return (int)n;
}

inline double ev_ns(const sycl::event& e0, const sycl::event& e1) {
    auto s = e0.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto t = e1.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (double)(t - s);
}

// launch(iter) returns {first_event, last_event} of the work for one iteration.
// Returns the median device time in microseconds.
inline double time_us(sycl::queue& q,
                      const std::function<std::pair<sycl::event, sycl::event>(int)>& launch) {
    for (int i = 0; i < WARMUP; i++) launch(i);
    q.wait();
    std::vector<std::pair<sycl::event, sycl::event>> evs;
    evs.reserve(NRUNS);
    for (int i = 0; i < NRUNS; i++) evs.push_back(launch(WARMUP + i));
    q.wait();
    std::vector<double> t;
    t.reserve(NRUNS);
    for (auto& p : evs) t.push_back(ev_ns(p.first, p.second) * 1e-3);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

inline double time_us1(sycl::queue& q, const std::function<sycl::event(int)>& launch) {
    return time_us(q, [&](int i) { sycl::event e = launch(i); return std::make_pair(e, e); });
}

// RESULT <skill> <shape> <median_us> us <value> <unit> [<value2> <unit2>]
inline void print_result(const char* skill, const std::string& shape, double us,
                         double bytes, double flops, bool flops_primary) {
    double gbs = bytes / (us * 1e-6) / 1e9;
    double tfs = flops / (us * 1e-6) / 1e12;
    if (flops_primary)
        std::printf("RESULT %s %s %.3f us %.3f TFLOP/s %.2f GB/s\n", skill, shape.c_str(), us, tfs, gbs);
    else if (flops > 0)
        std::printf("RESULT %s %s %.3f us %.2f GB/s %.3f TFLOP/s\n", skill, shape.c_str(), us, gbs, tfs);
    else
        std::printf("RESULT %s %s %.3f us %.2f GB/s\n", skill, shape.c_str(), us, gbs);
    std::fflush(stdout);
}

inline void print_check(const char* skill, const std::string& what, bool ok, double max_err,
                        const char* extra = "") {
    std::printf("%s %s %s max_err=%.6g %s\n", ok ? "PASS" : "FAIL", skill, what.c_str(),
                max_err, extra);
    std::fflush(stdout);
}

template <typename T>
void fill_uniform(std::vector<T>& v, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = T(d(rng));
}

// Allocate `n` device copies of `count` elements and replicate `host` into each.
template <typename T>
std::vector<T*> alloc_copies(sycl::queue& q, size_t count, int n, const std::vector<T>* host) {
    std::vector<T*> p(n);
    for (int i = 0; i < n; i++) {
        p[i] = sycl::malloc_device<T>(count, q);
        if (!p[i]) { std::fprintf(stderr, "malloc_device failed (%zu B)\n", count * sizeof(T)); std::exit(2); }
        if (host) q.memcpy(p[i], host->data(), count * sizeof(T));
        else      q.memset(p[i], 0, count * sizeof(T));
    }
    q.wait();
    return p;
}

template <typename T>
void free_copies(sycl::queue& q, std::vector<T*>& p) {
    for (auto* x : p) sycl::free(x, q);
    p.clear();
}

inline float h2f(sycl::half h) { return (float)h; }

}  // namespace bench
