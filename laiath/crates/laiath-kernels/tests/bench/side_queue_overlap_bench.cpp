// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Side-queue overlap microbenchmark (10-18 dgpu-prefetch, kernel-design-impl overlap diagnosis).
// Standalone (not built by cargo; no server, no engine). Build + run inside the oneAPI container:
//   icpx -fsycl -O2 side_queue_overlap_bench.cpp -o sqbench -lze_loader
//   ./sqbench --reps=3 --mainmb=64 --kpl=10 prod copyonly memcpy ze      # engine serialization
//   ./sqbench --reps=3 --mainmb=64 --kpl=4 --hostreads=2 --useful=20 --sideq=prof hostsel prod
//   ./sqbench --mainmb=64 --sideq=prof pair                               # PAIR / CHAIN / STAGELIKE
// Stream modes: the main in-order queue runs a decode-like stream (per layer `kpl` VRAM-streaming
// kernels + `hostreads` 2 MB pinned-host reads = SMoE host experts); per token 26 x 2 MB host->VRAM
// stage copies interleave with it. Side paths: prod (marker + select + EU copy + publish, as
// moe_prefetch.cpp), prod_nomarker, copyonly / fused (EU copy kernel only), tokcopy (one 32 MB copy
// kernel per token), memcpy (SYCL memcpy on the side queue = copy engine), ze (L0 immediate list on
// the copy-only ordinal), hostsel (host thread waits the "predictor" event, then a BCS memcpy).
// --sideq=none|prof|low|high|ooo, --mainprof=0|1|2 (2 = out-of-order main), --copywg=N,
// --useful=PCT (staged layers whose first host read becomes a VRAM read), --late=1.
// RESULT gain_pct = main_alone / main_with_side - 1 (the prefetch-ON vs OFF model).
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
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

constexpr int kCopyWg = 256, kCopyVecs = 4;
constexpr uint64_t kCopyChunk = uint64_t(kCopyWg) * 16 * kCopyVecs;

struct Cfg {
    int tokens = 10, layers = 40, kpl = 6, stages_per_tok = 26;
    size_t main_bytes = 16u << 20, slot = 2039808;
    int reps = 5;
    int copy_wg_limit = 0;  // 0 = one WG per 16 KiB chunk; else grid-stride with this many WGs
    int useful_pct = 0;     // staged layers whose first host read becomes a VRAM slot read
    int late_pos = 0;       // 1: submit the stage after the layer's host reads
    int host_reads = 0;     // per layer: main kernels that each read one 2 MB pinned host block (SMoE host read)
};

static ze_command_list_handle_t make_imm(sycl::queue& q, bool copy, uint32_t index, ze_command_queue_priority_t prio,
                                         uint32_t* ord_out) {
    auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    uint32_t ng = 0;
    zeDeviceGetCommandQueueGroupProperties(zdev, &ng, nullptr);
    std::vector<ze_command_queue_group_properties_t> gp(ng);
    for (auto& g : gp) { g = {}; g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; }
    zeDeviceGetCommandQueueGroupProperties(zdev, &ng, gp.data());
    int ord = -1;
    for (uint32_t i = 0; i < ng; ++i) {
        bool c = gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
        bool m = gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
        if (copy && m && !c && ord < 0) ord = int(i);
        if (!copy && c && ord < 0) ord = int(i);
    }
    if (ord < 0) { std::fprintf(stderr, "no ordinal\n"); std::exit(3); }
    ze_command_queue_desc_t qd{};
    qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qd.ordinal = uint32_t(ord);
    qd.index = index;
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qd.priority = prio;
    ze_command_list_handle_t cl = nullptr;
    ze_result_t r = zeCommandListCreateImmediate(zctx, zdev, &qd, &cl);
    if (r != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "zeCommandListCreateImmediate 0x%x\n", r); std::exit(3); }
    if (ord_out) *ord_out = uint32_t(ord);
    return cl;
}

static void print_groups(sycl::queue& q) {
    auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    uint32_t ng = 0;
    zeDeviceGetCommandQueueGroupProperties(zdev, &ng, nullptr);
    std::vector<ze_command_queue_group_properties_t> gp(ng);
    for (auto& g : gp) { g = {}; g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; }
    zeDeviceGetCommandQueueGroupProperties(zdev, &ng, gp.data());
    for (uint32_t i = 0; i < ng; ++i)
        std::printf("GROUP ord=%u flags=0x%x compute=%d copy=%d numQueues=%u\n", i, gp[i].flags,
                    !!(gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE),
                    !!(gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY), gp[i].numQueues);
}

struct Ctx {
    sycl::queue* main;
    sycl::queue* side;
    sycl::queue* bcs = nullptr;  // in-order queue used only for memcpy (copy engine)
    uint64_t* host_tag = nullptr;  // pinned host word with a READY tag value (BCS publish)
    ze_command_list_handle_t zcl = nullptr;
    uint8_t* vram_main;
    uint64_t* sink;
    std::vector<uint8_t*> host_src;
    uint8_t* slots;  // 16 slots
    uint64_t* plan;  // device: 16 entries
    uint64_t* tags;
    std::vector<uint8_t*> host_main;  // host blocks read by main (distinct from copy sources)
    uint32_t hm_next = 0;
};

static sycl::event main_kernel(Ctx& c, const Cfg& g) {
    const size_t n = g.main_bytes / 16;
    const sycl::uint4* src = reinterpret_cast<const sycl::uint4*>(c.vram_main);
    uint64_t* sink = c.sink;
    // 160 WGs x 256: grid-stride over the buffer (fills all Xe cores)
    return c.main->parallel_for(sycl::nd_range<1>(160 * 256, 256), [=](sycl::nd_item<1> it) {
        size_t gid = it.get_global_id(0);
        uint32_t acc = 0;
        for (size_t i = gid; i < n; i += 160 * 256) {
            sycl::uint4 v = src[i];
            acc ^= v.x() + v.y() * 3u + v.z() * 5u + v.w() * 7u;
        }
        if (acc == 0x12345678u) sink[0] = acc;
    });
}

static sycl::event host_read_kernel(Ctx& c, const Cfg& g, const uint8_t* override = nullptr) {
    const sycl::uint4* src = reinterpret_cast<const sycl::uint4*>(override ? override : c.host_main[c.hm_next++ % c.host_main.size()]);
    const size_t n = g.slot / 16;
    uint64_t* sink = c.sink;
    // expert-GEMV-like: 64 WGs x 256 stream the block once
    return c.main->parallel_for(sycl::nd_range<1>(64 * 256, 256), [=](sycl::nd_item<1> it) {
        size_t gid = it.get_global_id(0);
        uint32_t acc = 0;
        for (size_t i = gid; i < n; i += 64 * 256) { sycl::uint4 v = src[i]; acc ^= v.x() + v.y() * 3u + v.z() * 5u + v.w() * 7u; }
        if (acc == 0x12345678u) sink[0] = acc;
    });
}

static void copy_kernel(sycl::queue& q, Ctx& c, const Cfg& g, uint32_t j, sycl::event* dep) {
    const uint64_t chunks = (g.slot + kCopyChunk - 1) / kCopyChunk;
    const uint64_t* plan = c.plan;
    uint8_t* slots = c.slots;
    const uint64_t slot_bytes = g.slot;
    const uint32_t nwg = g.copy_wg_limit > 0 ? uint32_t(g.copy_wg_limit) : uint32_t(chunks);
    q.submit([&](sycl::handler& h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(sycl::nd_range<1>(size_t(nwg) * kCopyWg, kCopyWg), [=](sycl::nd_item<1> it) {
            const uint32_t lid = it.get_local_id(0);
            const uint64_t srcp = plan[j];
            if (srcp == 0) return;
            for (uint64_t cc = it.get_group(0); cc < chunks; cc += nwg) {
                const uint64_t local = cc * kCopyChunk;
                const uint64_t rem = slot_bytes - local;
                const uint64_t nb = rem < kCopyChunk ? rem : kCopyChunk;
                const sycl::uint4* sv = reinterpret_cast<const sycl::uint4*>(srcp + local);
                sycl::uint4* dv = reinterpret_cast<sycl::uint4*>(slots + uint64_t(j) * slot_bytes + local);
                const uint32_t nv = uint32_t(nb >> 4);
                sycl::uint4 v[kCopyVecs];
#pragma unroll
                for (int k = 0; k < kCopyVecs; ++k) { uint32_t i = k * kCopyWg + lid; if (i < nv) v[k] = sv[i]; }
#pragma unroll
                for (int k = 0; k < kCopyVecs; ++k) { uint32_t i = k * kCopyWg + lid; if (i < nv) dv[i] = v[k]; }
            }
        });
    });
}

// One side stage for staging slot j from host source s.
static void side_stage(Ctx& c, const Cfg& g, const std::string& mode, uint32_t j, uint32_t s) {
    uint8_t* dst = c.slots + size_t(j) * g.slot;
    uint8_t* src = c.host_src[s];
    if (mode == "tokcopy") {  // one kernel copying all 16 planned slots (32 MB), 64 WGs grid-stride
        const uint64_t* plan = c.plan;
        uint8_t* slots = c.slots;
        const size_t n = g.slot / 16, sb = g.slot;
        c.side->parallel_for(sycl::nd_range<1>(64 * 256, 256), [=](sycl::nd_item<1> it) {
            for (uint32_t jj = 0; jj < 16; ++jj) {
                const sycl::uint4* sv = reinterpret_cast<const sycl::uint4*>(plan[jj]);
                sycl::uint4* dv = reinterpret_cast<sycl::uint4*>(slots + jj * sb);
                for (size_t i = it.get_global_id(0); i < n; i += 64 * 256) dv[i] = sv[i];
            }
        });
        return;
    }
    if (mode == "ze") {
        zeCommandListAppendMemoryCopy(c.zcl, dst, src, g.slot, nullptr, 0, nullptr);
        return;
    }
    if (mode == "memcpy") { c.side->memcpy(dst, src, g.slot); return; }
    if (mode == "bcs_pub") {  // BCS copy, then a side-queue (CCS) publish kernel depending on it
        sycl::event ce = c.bcs->memcpy(dst, src, g.slot);
        uint64_t* tags = c.tags;
        c.side->submit([&](sycl::handler& h) { h.depends_on(ce); h.single_task([=]() { tags[j] |= 1ull; }); });
        return;
    }
    if (mode == "bcs_bcspub") {  // BCS copy, then an 8-byte BCS H2D tag write (publish on the copy engine)
        c.bcs->memcpy(dst, src, g.slot);
        c.bcs->memcpy(c.tags + j, c.host_tag, 8);
        return;
    }
    if (mode == "bcs_marker_bcspub") {  // + the copy depends on a main-queue marker
        sycl::event m = c.main->ext_oneapi_submit_barrier();
        c.bcs->submit([&](sycl::handler& h) { h.depends_on(m); h.memcpy(dst, src, g.slot); });
        c.bcs->memcpy(c.tags + j, c.host_tag, 8);
        return;
    }
    if (mode == "memcpy_kernel_marker") {  // memcpy depending on a main marker
        sycl::event m = c.main->ext_oneapi_submit_barrier();
        c.side->submit([&](sycl::handler& h) { h.depends_on(m); h.memcpy(dst, src, g.slot); });
        return;
    }
    // kernel-based modes: plan[j] must be set on device. Pre-set at init (plan[j] = host_src[s] fixed mapping j==s%16)
    bool marker = mode.find("nomarker") == std::string::npos && mode.find("copyonly") == std::string::npos;
    bool three = mode.find("prod") != std::string::npos;
    sycl::event m;
    if (marker) m = c.main->ext_oneapi_submit_barrier();
    uint64_t* tags = c.tags;
    uint64_t* plan = c.plan;
    uint64_t sp = reinterpret_cast<uint64_t>(src);
    if (three) {
        c.side->submit([&](sycl::handler& h) {
            if (marker) h.depends_on(m);
            h.single_task([=]() { tags[j] = (uint64_t(j) << 1); plan[j] = sp; });
        });
        copy_kernel(*c.side, c, g, j, nullptr);
        c.side->single_task([=]() { tags[j] |= 1ull; });
    } else {
        copy_kernel(*c.side, c, g, j, marker ? &m : nullptr);
    }
}

struct HostSel {
    std::mutex mu;
    std::condition_variable cv;
    struct Item { sycl::event e; uint8_t* dst; uint8_t* src; };
    std::deque<Item> q;
    bool stop = false;
    std::vector<std::pair<sycl::event, sycl::event>> done;  // (marker, copy)
    std::thread th;
};

static int run_mode(Ctx& c, const Cfg& g, const std::string& mode, bool with_main, bool with_side, double* main_ms,
                    double* side_ms) {
    c.main->wait();
    if (c.side) c.side->wait();
    if (c.zcl) zeCommandListHostSynchronize(c.zcl, UINT64_MAX);
    const bool hostsel = mode == "hostsel";
    HostSel hs;
    if (hostsel && with_side) {
        hs.th = std::thread([&]() {
            for (;;) {
                HostSel::Item it;
                {
                    std::unique_lock<std::mutex> lk(hs.mu);
                    hs.cv.wait(lk, [&] { return hs.stop || !hs.q.empty(); });
                    if (hs.q.empty()) return;
                    it = hs.q.front();
                    hs.q.pop_front();
                }
                // host select would run here: wait for the predictor (marker) event, then a BCS copy
                while (it.e.get_info<sycl::info::event::command_execution_status>() !=
                       sycl::info::event_command_status::complete) {}
                sycl::event ce = c.side->memcpy(it.dst, it.src, g.slot);
                hs.done.push_back({it.e, ce});
            }
        });
    }
    auto t0 = clk::now();
    uint32_t stage = 0;
    for (int t = 0; t < g.tokens; ++t) {
        for (int l = 0; l < g.layers; ++l) {
            sycl::event e1;
            if (with_main) e1 = main_kernel(c, g);
            const bool staged = with_side && l < g.stages_per_tok;
            const uint32_t j = stage % 16, s = stage % uint32_t(c.host_src.size());
            const bool useful = staged && int(stage % 100) < g.useful_pct;
            auto do_stage = [&]() {
                if (hostsel) {
                    std::lock_guard<std::mutex> lk(hs.mu);
                    hs.q.push_back({e1, c.slots + size_t(j) * g.slot, c.host_src[s]});
                    hs.cv.notify_one();
                } else {
                    side_stage(c, g, mode, j, s);
                }
            };
            if (staged && !g.late_pos) do_stage();
            if (with_main) for (int k = 1; k < g.kpl; ++k) main_kernel(c, g);
            if (with_main) for (int k = 0; k < g.host_reads; ++k)
                host_read_kernel(c, g, (k == 0 && useful) ? c.slots + size_t(j) * g.slot : nullptr);
            if (staged && g.late_pos) do_stage();
            if (staged) ++stage;
        }
    }
    c.main->wait();
    *main_ms = ms_since(t0);
    if (hostsel && with_side) {
        { std::lock_guard<std::mutex> lk(hs.mu); hs.stop = true; hs.cv.notify_one(); }
        hs.th.join();
    }
    if (c.side) c.side->wait();
    if (c.bcs) c.bcs->wait();
    if (c.zcl) zeCommandListHostSynchronize(c.zcl, UINT64_MAX);
    *side_ms = ms_since(t0);
    if (hostsel && with_side && !hs.done.empty()) {
        std::vector<double> lat, start;
        for (auto& d : hs.done) {
            try {
                uint64_t me = d.first.get_profiling_info<sycl::info::event_profiling::command_end>();
                uint64_t cs = d.second.get_profiling_info<sycl::info::event_profiling::command_start>();
                uint64_t ce = d.second.get_profiling_info<sycl::info::event_profiling::command_end>();
                lat.push_back((double(ce) - double(me)) / 1e3);
                start.push_back((double(cs) - double(me)) / 1e3);
            } catch (...) {}
        }
        std::sort(lat.begin(), lat.end());
        std::sort(start.begin(), start.end());
        if (!lat.empty())
            std::printf("HOSTSEL n=%zu marker_end->copy_start_us p50=%.1f p90=%.1f | marker_end->copy_end_us p50=%.1f p90=%.1f p99=%.1f\n",
                        lat.size(), start[start.size() / 2], start[start.size() * 9 / 10], lat[lat.size() / 2],
                        lat[lat.size() * 9 / 10], lat[lat.size() * 99 / 100]);
    }
    return 0;
}

int main(int argc, char** argv) {
    Cfg g;
    std::vector<std::string> modes;
    std::string side_props = "none";
    int mainprof = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&](const char* k) -> const char* { size_t n = std::strlen(k); return a.compare(0, n, k) == 0 ? a.c_str() + n : nullptr; };
        if (auto v = val("--tokens=")) g.tokens = std::atoi(v);
        else if (auto v = val("--kpl=")) g.kpl = std::atoi(v);
        else if (auto v = val("--mainmb=")) g.main_bytes = size_t(std::atoi(v)) << 20;
        else if (auto v = val("--stages=")) g.stages_per_tok = std::atoi(v);
        else if (auto v = val("--reps=")) g.reps = std::atoi(v);
        else if (auto v = val("--copywg=")) g.copy_wg_limit = std::atoi(v);
        else if (auto v = val("--useful=")) g.useful_pct = std::atoi(v);
        else if (auto v = val("--late=")) g.late_pos = std::atoi(v);
        else if (auto v = val("--hostreads=")) g.host_reads = std::atoi(v);
        else if (auto v = val("--mainprof=")) mainprof = std::atoi(v);
        else if (auto v = val("--sideq=")) side_props = v;  // none|low|high|ooo|zeccs|zeccs_low
        else modes.push_back(a);
    }
    if (modes.empty()) modes = {"prod", "prod_nomarker", "copyonly", "fused"};
    sycl::device dev{sycl::gpu_selector_v};
    sycl::queue mq = mainprof == 2 ? sycl::queue{dev, {sycl::property::queue::enable_profiling{}}}
                   : mainprof ? sycl::queue{dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}}
                              : sycl::queue{dev, {sycl::property::queue::in_order{}}};
    std::printf("MAINPROF %d\n", mainprof);
    std::printf("DEV %s\n", dev.get_info<sycl::info::device::name>().c_str());
    print_groups(mq);
    sycl::queue* sq = nullptr;
    namespace exo = sycl::ext::oneapi::property::queue;
    if (side_props == "prof") sq = new sycl::queue{mq.get_context(), dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
    else if (side_props == "none") sq = new sycl::queue{mq.get_context(), dev, {sycl::property::queue::in_order{}}};
    else if (side_props == "low") sq = new sycl::queue{mq.get_context(), dev, {sycl::property::queue::in_order{}, exo::priority_low{}}};
    else if (side_props == "high") sq = new sycl::queue{mq.get_context(), dev, {sycl::property::queue::in_order{}, exo::priority_high{}}};
    else if (side_props == "ooo") sq = new sycl::queue{mq.get_context(), dev};
    else if (side_props == "zeccs" || side_props == "zeccs_low" || side_props == "zeccs1") {
        ze_command_list_handle_t cl = make_imm(mq, false, side_props == "zeccs1" ? 1 : 0,
                                               side_props == "zeccs_low" ? ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW
                                                                         : ZE_COMMAND_QUEUE_PRIORITY_NORMAL, nullptr);
        sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::queue> in{
            cl, dev, sycl::ext::oneapi::level_zero::ownership::keep, {sycl::property::queue::in_order{}}};
        sq = new sycl::queue(sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(in, mq.get_context()));
    }
    std::printf("SIDEQ %s\n", side_props.c_str());
    Ctx c{};
    c.main = &mq;
    c.side = sq;
    c.vram_main = sycl::malloc_device<uint8_t>(g.main_bytes, mq);
    mq.memset(c.vram_main, 1, g.main_bytes).wait();
    c.sink = sycl::malloc_device<uint64_t>(1, mq);
    for (int i = 0; i < 26; ++i) {
        uint8_t* h = sycl::malloc_host<uint8_t>(g.slot, mq);
        std::memset(h, i + 1, g.slot);
        c.host_src.push_back(h);
    }
    for (int i = 0; i < 160; ++i) {  // 320 MB of distinct host blocks so main host reads are not cached
        uint8_t* h = sycl::malloc_host<uint8_t>(g.slot, mq);
        std::memset(h, i + 7, g.slot);
        c.host_main.push_back(h);
    }
    c.slots = sycl::malloc_device<uint8_t>(16 * g.slot, mq);
    c.bcs = new sycl::queue{mq.get_context(), dev, {sycl::property::queue::in_order{}}};
    c.host_tag = sycl::malloc_host<uint64_t>(1, mq);
    *c.host_tag = 1;
    c.plan = sycl::malloc_device<uint64_t>(16, mq);
    c.tags = sycl::malloc_device<uint64_t>(16, mq);
    {
        std::vector<uint64_t> p(16);
        for (int j = 0; j < 16; ++j) p[j] = reinterpret_cast<uint64_t>(c.host_src[j]);
        mq.memcpy(c.plan, p.data(), 16 * 8).wait();
    }
    if (std::find(modes.begin(), modes.end(), "pair") != modes.end()) {
        // Two long kernels, one per queue, in both submission orders; device timestamps.
        auto kcopy = [&](sycl::queue& q, uint32_t nwg, uint32_t reps) {
            // PCIe-real: 16 distinct 2 MB pinned host blocks (plan[]) -> VRAM slots, `reps` passes
            const uint64_t* plan = c.plan;
            uint8_t* slots = c.slots;
            const size_t n = g.slot / 16;
            const size_t sb = g.slot;
            return q.parallel_for(sycl::nd_range<1>(size_t(nwg) * 256, 256), [=](sycl::nd_item<1> it) {
                for (uint32_t r = 0; r < reps; ++r)
                    for (uint32_t j = 0; j < 16; ++j) {
                        const sycl::uint4* sv = reinterpret_cast<const sycl::uint4*>(plan[j]);
                        sycl::uint4* dv = reinterpret_cast<sycl::uint4*>(slots + j * sb);
                        for (size_t i = it.get_global_id(0); i < n; i += size_t(nwg) * 256) dv[i] = sv[i];
                    }
            });
        };
        auto kvram = [&](sycl::queue& q, uint32_t nwg, uint32_t reps) {
            const sycl::uint4* src = reinterpret_cast<const sycl::uint4*>(c.vram_main);
            uint64_t* sink = c.sink;
            const size_t n = g.main_bytes / 16;
            return q.parallel_for(sycl::nd_range<1>(size_t(nwg) * 256, 256), [=](sycl::nd_item<1> it) {
                uint32_t acc = 0;
                for (uint32_t r = 0; r < reps; ++r)
                    for (size_t i = it.get_global_id(0); i < n; i += size_t(nwg) * 256) { sycl::uint4 v = src[i]; acc ^= v.x() + r; }
                if (acc == 0x12345678u) sink[0] = acc;
            });
        };
        auto ts = [](sycl::event& e, uint64_t* s, uint64_t* en) {
            *s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
            *en = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        };
        for (int order = 0; order < 2; ++order) {
            for (int wgcase = 0; wgcase < 2; ++wgcase) {
                uint32_t mw = wgcase ? 8 : 160, sw = 64;
                for (int rep = 0; rep < 2; ++rep) {
                    mq.wait(); sq->wait();
                    sycl::event em, es;
                    if (order == 0) { em = kvram(mq, mw, wgcase ? 40 : 600); es = kcopy(*sq, sw, 4); }
                    else { es = kcopy(*sq, sw, 4); em = kvram(mq, mw, wgcase ? 40 : 600); }
                    mq.wait(); sq->wait();
                    uint64_t ms_, me_, ss_, se_;
                    ts(em, &ms_, &me_); ts(es, &ss_, &se_);
                    uint64_t b = std::min(ms_, ss_);
                    std::printf("PAIR order=%s main_wg=%u main[%.2f..%.2f]ms side[%.2f..%.2f]ms\n",
                                order == 0 ? "main_first" : "side_first", mw, (ms_ - b) / 1e6, (me_ - b) / 1e6,
                                (ss_ - b) / 1e6, (se_ - b) / 1e6);
                }
            }
        }
        // Chains: does an in-order successor wait for the OTHER queue's in-flight kernel?
        for (int rep = 0; rep < 2; ++rep) {
            mq.wait(); sq->wait();
            sycl::event em = kvram(mq, 8, 40);          // long main kernel (~10 ms)
            sycl::event s1 = kcopy(*sq, 64, 1);         // short side kernel (~1.3 ms)
            sycl::event s2 = kcopy(*sq, 64, 1);         // its in-order successor
            mq.wait(); sq->wait();
            uint64_t a0, a1, b0, b1, c0, c1;
            ts(em, &a0, &a1); ts(s1, &b0, &b1); ts(s2, &c0, &c1);
            uint64_t b = std::min(a0, b0);
            std::printf("CHAIN side2 main[%.2f..%.2f] s1[%.2f..%.2f] s2[%.2f..%.2f]\n", (a0 - b) / 1e6, (a1 - b) / 1e6,
                        (b0 - b) / 1e6, (b1 - b) / 1e6, (c0 - b) / 1e6, (c1 - b) / 1e6);
            mq.wait(); sq->wait();
            sycl::event f1 = kcopy(*sq, 64, 4);         // long side kernel (~5 ms)
            sycl::event m1 = kvram(mq, 8, 2);           // short main kernel
            sycl::event m2 = kvram(mq, 8, 2);           // its in-order successor
            mq.wait(); sq->wait();
            ts(f1, &a0, &a1); ts(m1, &b0, &b1); ts(m2, &c0, &c1);
            b = std::min(a0, b0);
            std::printf("CHAIN main2 side[%.2f..%.2f] m1[%.2f..%.2f] m2[%.2f..%.2f]\n", (a0 - b) / 1e6, (a1 - b) / 1e6,
                        (b0 - b) / 1e6, (b1 - b) / 1e6, (c0 - b) / 1e6, (c1 - b) / 1e6);
        }
        for (int v = 0; v < 3; ++v) {
            mq.wait(); sq->wait();
            sycl::event em = kvram(mq, 8, 40);          // long main kernel (~10 ms)
            sycl::event s1 = kcopy(*sq, 64, 1);         // short side kernel (~1.3 ms)
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            if (v == 1) s1.wait();                      // host observes s1 complete
            if (v == 2) sq->wait();                     // host waits the side queue
            sycl::event s2 = kcopy(*sq, 64, 1);
            mq.wait(); sq->wait();
            uint64_t a0, a1, b0, b1, c0, c1;
            ts(em, &a0, &a1); ts(s1, &b0, &b1); ts(s2, &c0, &c1);
            uint64_t b = std::min(a0, b0);
            std::printf("CHAINGAP v=%s main[%.2f..%.2f] s1[%.2f..%.2f] s2[%.2f..%.2f]%c", v == 0 ? "sleep" : v == 1 ? "event_wait" : "queue_wait",
                        (a0 - b) / 1e6, (a1 - b) / 1e6, (b0 - b) / 1e6, (b1 - b) / 1e6, (c0 - b) / 1e6, (c1 - b) / 1e6, 10);
        }
        for (int v = 0; v < 4; ++v) {
            mq.wait(); sq->wait();
            sycl::event p0 = kcopy(*sq, 64, 1);         // previous stage's last side command
            if (v == 3) p0.wait(); else sq->wait();
            sycl::event em = kvram(mq, 8, 40);          // long main reader (~10 ms)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            sycl::event s1 = sq->single_task([=]() {});  // select-like
            if (v >= 1) s1.wait();
            std::this_thread::sleep_for(std::chrono::milliseconds(v == 2 ? 2 : 0));
            sycl::event s2 = kcopy(*sq, 64, 1);         // copy
            mq.wait(); sq->wait();
            uint64_t a0, a1, b0, b1, c0, c1;
            ts(em, &a0, &a1); ts(s1, &b0, &b1); ts(s2, &c0, &c1);
            uint64_t b = a0;
            std::printf("STAGELIKE v=%d main[%.2f..%.2f] sel[%.2f..%.2f] copy[%.2f..%.2f]%c", v,
                        (a0 - b) / 1e6, (a1 - b) / 1e6, (double(b0) - b) / 1e6, (double(b1) - b) / 1e6, (double(c0) - b) / 1e6, (double(c1) - b) / 1e6, 10);
        }
        for (int v = 0; v < 4; ++v) {
            mq.wait(); sq->wait();
            // previous stage: select + copy + publish, then drained (queue wait)
            sq->single_task([=]() {});
            kcopy(*sq, 64, 1);
            sycl::event pub = sq->single_task([=]() {});
            if (v == 1 || v == 3) pub.wait(); else sq->wait();
            sycl::event ma = kvram(mq, 8, 1);            // resolve-like
            sycl::event mb = kvram(mq, 8, 1);            // patch-like
            sycl::event em = kvram(mq, 8, 150);          // long reader
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            if (v >= 2) { auto le = sq->ext_oneapi_get_last_event(); if (le) le->wait(); }
            sycl::event s1 = sq->single_task([=]() {});  // select
            s1.wait();
            sycl::event s2 = kcopy(*sq, 64, 1);          // copy
            mq.wait(); sq->wait();
            uint64_t a0, a1, b0, b1, c0, c1;
            ts(em, &a0, &a1); ts(s1, &b0, &b1); ts(s2, &c0, &c1);
            uint64_t b = a0;
            std::printf("NEGLIKE v=%d reader[%.2f..%.2f] sel[%.2f..%.2f] copy[%.2f..%.2f]%c", v,
                        0.0, (a1 - b) / 1e6, (double(b0) - b) / 1e6, (double(b1) - b) / 1e6, (double(c0) - b) / 1e6, (double(c1) - b) / 1e6, 10);
        }
        // solo references
        for (int wgcase = 0; wgcase < 2; ++wgcase) {
            sycl::event em = kvram(mq, wgcase ? 8 : 160, wgcase ? 40 : 600); mq.wait();
            uint64_t a, b2; ts(em, &a, &b2);
            std::printf("SOLO main_wg=%u %.2f ms\n", wgcase ? 8 : 160, (b2 - a) / 1e6);
        }
        sycl::event es = kcopy(*sq, 64, 4); sq->wait();
        uint64_t a, b2; ts(es, &a, &b2);
        std::printf("SOLO side copy %.2f ms\n", (b2 - a) / 1e6);
        return 0;
    }
    bool need_ze = std::find(modes.begin(), modes.end(), "ze") != modes.end();
    if (need_ze) {
        uint32_t ord = 0;
        c.zcl = make_imm(mq, true, 0, ZE_COMMAND_QUEUE_PRIORITY_NORMAL, &ord);
        std::printf("ZE copy ordinal=%u\n", ord);
    }
    std::printf("CFG hostreads=%d useful=%d late=%d tokens=%d layers=%d kpl=%d stages/tok=%d mainMB=%zu\n", g.host_reads, g.useful_pct, g.late_pos, g.tokens, g.layers, g.kpl, g.stages_per_tok, g.main_bytes >> 20);
    const double side_bytes = double(g.tokens) * g.stages_per_tok * g.slot;
    for (const auto& mode : modes) {
        std::vector<double> mm, mo, so, both_m, both_s;
        double a, b;
        run_mode(c, g, mode, true, true, &a, &b);  // warmup
        for (int r = 0; r < g.reps; ++r) {
            run_mode(c, g, mode, true, false, &a, &b); mm.push_back(a);
            run_mode(c, g, mode, false, true, &a, &b); so.push_back(b);
            run_mode(c, g, mode, true, true, &a, &b); both_m.push_back(a); both_s.push_back(b);
        }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        double m0 = med(mm), s0 = med(so), bm = med(both_m), bs = med(both_s);
        std::printf("RESULT gain_pct=%.1f mode=%s sideq=%s main_alone_ms=%.2f side_alone_ms=%.2f side_GBps=%.1f both_main_ms=%.2f "
                    "both_side_ms=%.2f main_slowdown_pct=%.1f serial_sum_ms=%.2f\n",
                    (m0 / bm - 1) * 100, mode.c_str(), side_props.c_str(), m0, s0, side_bytes / (s0 * 1e6), bm, bs, (bm / m0 - 1) * 100,
                    m0 + s0);
        std::fflush(stdout);
    }
    return 0;
}
