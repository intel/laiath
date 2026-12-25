// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Host submit-cost microbenchmark (WP-R4-X, plan-r4-decode.md X1). Standalone, not built by cargo.
//   icpx -fsycl -O2 submit_cost_bench.cpp -o submit_cost_bench -lze_loader
//   (box note: if level_zero/ze_api.h is not installed add -I<dir with level_zero/ze_api.h>, and if
//    -lze_loader has no dev symlink pass /usr/lib/x86_64-linux-gnu/libze_loader.so.1 instead)
//   ./submit_cost_bench [--reps=3] [--n=717] [--iters=200] [V0 V1 ... V6]   (no variant args = all)
// Mimics the decode submit pattern: N (717) tiny kernels back to back on one in_order queue, one
// queue.wait() per iteration. Host cost is the wall time of each submit call (steady_clock around the
// call), so it measures the CPU side only; the device work (a 64-item increment) is negligible.
//   V0 as-is: in_order + enable_profiling, handler submit (product config)
//   V1 in_order, no profiling
//   V2 V1 + sycl::ext::oneapi::property::queue::discard_events (deprecated property; UNSUPPORTED if it throws)
//   V3 V1 + handler-free sycl::ext::oneapi::experimental::single_task / nd_launch
//   V4 command_graph: record N submits once, replay (per-node cost = replay host time / N)
//   V5 probe: aspect::ext_oneapi_limited_graph / ext_oneapi_graph, backend name, L0 driver version
//   V6 raw Level Zero immediate command list, zeCommandListAppendMemoryFill of 64 B (API-floor proxy;
//      no kernel object, so it is a lower bound of one L0 append, not of a kernel launch)
// Output: SUBMIT_COST <variant> us_per_submit=<mean> p95=<p95 of per-submit> [extra]; UNSUPPORTED <variant> <reason>.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if __has_include(<sycl/ext/oneapi/experimental/enqueue_functions.hpp>)
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#define HAVE_ENQ_FN 1
#else
#define HAVE_ENQ_FN 0
#endif

namespace syclex = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock;
static double us_between(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

struct Stats { double mean = 0, p95 = 0, wall_us_per = 0; };

template <class SubmitOne, class Wait>
static Stats measure(int n, int iters, SubmitOne&& one, Wait&& wait) {
    std::vector<double> s;
    s.reserve(size_t(n) * iters);
    double wall = 0;
    for (int w = 0; w < 5; ++w) { for (int i = 0; i < n; ++i) one(i); wait(); }  // warmup
    for (int it = 0; it < iters; ++it) {
        auto w0 = clk::now();
        for (int i = 0; i < n; ++i) {
            auto t0 = clk::now();
            one(i);
            s.push_back(us_between(t0, clk::now()));
        }
        wait();
        wall += us_between(w0, clk::now());
    }
    Stats r;
    double sum = 0;
    for (double v : s) sum += v;
    r.mean = sum / s.size();
    std::sort(s.begin(), s.end());
    r.p95 = s[size_t(s.size() * 0.95)];
    r.wall_us_per = wall / (double(n) * iters);
    return r;
}

static void report(const char* v, const Stats& r, const char* extra = "") {
    std::printf("SUBMIT_COST %s us_per_submit=%.3f p95=%.3f wall_us_per_submit=%.3f %s\n", v, r.mean, r.p95,
                r.wall_us_per, extra);
    std::fflush(stdout);
}

struct IncK {
    int* p;
    void operator()(sycl::nd_item<1> it) const { if (it.get_global_id(0) == 0) p[0] += 1; }
};

int main(int argc, char** argv) {
    int reps = 3, n = 717, iters = 200;
    std::vector<std::string> want;
    for (int i = 1; i < argc; ++i) {
        if (!std::strncmp(argv[i], "--reps=", 7)) reps = std::atoi(argv[i] + 7);
        else if (!std::strncmp(argv[i], "--n=", 4)) n = std::atoi(argv[i] + 4);
        else if (!std::strncmp(argv[i], "--iters=", 8)) iters = std::atoi(argv[i] + 8);
        else want.push_back(argv[i]);
    }
    auto on = [&](const char* v) {
        if (want.empty()) return true;
        for (auto& w : want) if (w == v) return true;
        return false;
    };

    sycl::device dev{sycl::gpu_selector_v};
    std::printf("DEVICE %s backend=%s\n", dev.get_info<sycl::info::device::name>().c_str(),
                dev.get_backend() == sycl::backend::ext_oneapi_level_zero ? "level_zero" : "other");
    sycl::context ctx{dev};
    sycl::property_list inord{sycl::property::queue::in_order{}};
    sycl::property_list inord_prof{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
    int* buf = sycl::malloc_device<int>(64, dev, ctx);
    sycl::nd_range<1> nd{sycl::range<1>(64), sycl::range<1>(64)};

    for (int rep = 0; rep < reps; ++rep) {
        std::printf("REP %d\n", rep);
        if (on("V0")) {
            sycl::queue q{ctx, dev, inord_prof};
            auto r = measure(n, iters, [&](int) { q.parallel_for(nd, IncK{buf}); }, [&] { q.wait(); });
            report("V0", r);
        }
        if (on("V1")) {
            sycl::queue q{ctx, dev, inord};
            auto r = measure(n, iters, [&](int) { q.parallel_for(nd, IncK{buf}); }, [&] { q.wait(); });
            report("V1", r);
        }
        if (on("V2")) {
#ifdef SYCL_EXT_ONEAPI_QUEUE_EMPTY
            (void)0;
#endif
            try {
                sycl::queue q{ctx, dev,
                              sycl::property_list{sycl::property::queue::in_order{},
                                                  sycl::ext::oneapi::property::queue::discard_events{}}};
                auto r = measure(n, iters, [&](int) { q.parallel_for(nd, IncK{buf}); }, [&] { q.wait(); });
                report("V2", r);
            } catch (const sycl::exception& e) {
                std::printf("UNSUPPORTED V2 discard_events: %s\n", e.what());
            }
        }
        if (on("V3")) {
#if HAVE_ENQ_FN
            sycl::queue q{ctx, dev, inord};
            auto r = measure(n, iters,
                             [&](int) { syclex::nd_launch(q, nd, [p = buf](sycl::nd_item<1> it) {
                                            if (it.get_global_id(0) == 0) p[0] += 1; }); },
                             [&] { q.wait(); });
            report("V3", r);
#else
            std::printf("UNSUPPORTED V3 enqueue_functions.hpp not present in this compiler\n");
#endif
        }
        if (on("V4") || on("V5")) {
            bool lim = dev.has(sycl::aspect::ext_oneapi_limited_graph);
            bool full = dev.has(sycl::aspect::ext_oneapi_graph);
            if (on("V5") && rep == 0)
                std::printf("GRAPH_ASPECT ext_oneapi_graph=%d ext_oneapi_limited_graph=%d backend_version=%s\n", full,
                            lim, dev.get_info<sycl::info::device::driver_version>().c_str());
            if (on("V4")) {
                if (!(full || lim)) {
                    std::printf("UNSUPPORTED V4 device lacks ext_oneapi_graph / ext_oneapi_limited_graph\n");
                } else {
                    try {
                        sycl::queue q{ctx, dev, inord};
                        syclex::command_graph g{q.get_context(), q.get_device()};
                        auto r0 = clk::now();
                        g.begin_recording(q);
                        for (int i = 0; i < n; ++i) q.parallel_for(nd, IncK{buf});
                        g.end_recording();
                        double rec_us = us_between(r0, clk::now());
                        auto f0 = clk::now();
                        auto exec = g.finalize();
                        double fin_us = us_between(f0, clk::now());
                        std::vector<double> s;
                        for (int w = 0; w < 5; ++w) { q.ext_oneapi_graph(exec); q.wait(); }
                        double wall = 0;
                        for (int it = 0; it < iters; ++it) {
                            auto w0 = clk::now();
                            auto t0 = clk::now();
                            q.ext_oneapi_graph(exec);
                            s.push_back(us_between(t0, clk::now()) / n);
                            q.wait();
                            wall += us_between(w0, clk::now());
                        }
                        Stats r;
                        double sum = 0;
                        for (double v : s) sum += v;
                        r.mean = sum / s.size();
                        std::sort(s.begin(), s.end());
                        r.p95 = s[size_t(s.size() * 0.95)];
                        r.wall_us_per = wall / (double(n) * iters);
                        char ex[160];
                        std::snprintf(ex, sizeof ex, "(per node = replay host us / %d) record_us_per_node=%.3f finalize_ms=%.3f",
                                      n, rec_us / n, fin_us / 1000.0);
                        report("V4", r, ex);
                    } catch (const sycl::exception& e) {
                        std::printf("UNSUPPORTED V4 graph: %s\n", e.what());
                    }
                }
            }
        }
        if (on("V6")) {
            sycl::queue q{ctx, dev, inord};
            auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
            auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
            uint32_t ng = 0;
            zeDeviceGetCommandQueueGroupProperties(zdev, &ng, nullptr);
            std::vector<ze_command_queue_group_properties_t> gp(ng);
            for (auto& g : gp) { g = {}; g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; }
            zeDeviceGetCommandQueueGroupProperties(zdev, &ng, gp.data());
            int ord = -1;
            for (uint32_t i = 0; i < ng && ord < 0; ++i)
                if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) ord = int(i);
            ze_command_queue_desc_t qd{};
            qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
            qd.ordinal = uint32_t(ord);
            qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            ze_command_list_handle_t cl = nullptr;
            if (ord < 0 || zeCommandListCreateImmediate(zctx, zdev, &qd, &cl) != ZE_RESULT_SUCCESS) {
                std::printf("UNSUPPORTED V6 no immediate command list\n");
            } else {
                int pat = 1;
                // one fence-like event to synchronise each iteration
                ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                                        ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
                ze_event_pool_handle_t pool;
                zeEventPoolCreate(zctx, &pd, 1, &zdev, &pool);
                ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST,
                                   ZE_EVENT_SCOPE_FLAG_HOST};
                ze_event_handle_t ev;
                zeEventCreate(pool, &ed, &ev);
                auto r = measure(n, iters,
                                 [&](int) { zeCommandListAppendMemoryFill(cl, buf, &pat, sizeof pat, 64, nullptr, 0, nullptr); },
                                 [&] {
                                     zeCommandListAppendBarrier(cl, ev, 0, nullptr);
                                     zeEventHostSynchronize(ev, UINT64_MAX);
                                     zeEventHostReset(ev);
                                 });
                report("V6", r, "(raw L0 immediate list, MemoryFill 64B append)");
                zeEventDestroy(ev);
                zeEventPoolDestroy(pool);
                zeCommandListDestroy(cl);
            }
        }
    }
    sycl::free(buf, ctx);
    return 0;
}
