// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// WP-R5-E / E1: standalone SDP decode phase1 sweep for the MiniCPM5-2B shape (16 q / 2 kv heads, head_dim 128, QLEN 1).
// Not built by cargo. The kernel TU is INCLUDED (no product edit); the product dispatch row is reproduced by calling the
// same templates the entry `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` calls.
//
// Build (box, oneAPI env sourced; see build_sdp_bench.sh next to the results):
//   icpx -fsycl -O2 -fno-associative-math -fno-reciprocal-math -ffp-contract=off -fsycl-targets=spir64 \
//        -fsycl-device-code-split=per_kernel -I laiath/crates/laiath-kernels/sycl \
//        laiath/crates/laiath-kernels/tests/bench/sdp_decode_sweep_bench.cpp -o sdp_sweep
// Run:   ./sdp_sweep [--al=1024,1140,1280,4096] [--reps=7] [--only=<substr>]      full sweep (E1)
//        ./sdp_sweep --selftest                                                     one deliberately invalid variant (RT-51)
//
// PRODUCT BASELINE (verified by reading, sdp_decode_multiq_v2_lgrf.cpp:1699-1710 and layer.rs:232): MiniCPM5-2B is 16/2/128
// (GQA 8). The `minicpm5_fast` row (n_q_heads == 32) does NOT apply; for attend_len <= 4096 (cs = 128) the product runs
// submit_multiq_v2_lgrf_phase1<128,16,2,1,QHPT=2,SPB=128,CS=128,paged> (scalar token loop; grid chunk_num x 2 kv x 4 AG
// = 72 threads at attend 1140). The fast kernel (submit_mq_fast_phase1, QHPT 8 / NSPLIT 4 / TB 8) is dispatched for 16/2/128
// only at cs = 2048. So `BASE_old_q2_cs128` below is the "current config"; every `fast_*` row is a CANDIDATE.
//
// Output lines:
//   DEVICE name=<> max_compute_units=<> max_work_group_size=<> local_mem_bytes=<> grf_mode=<jit|aot-dgrf>
//   VARIANT <name> us_hot=<> us_cold=<> bytes_equal=<0|1> maxabs=<> part_equal=<0|1|na> p2_us_hot=<> GBPS=<> [INVALID hot-cache]
//   VARIANT <name> INVALID (<reason>)
//   RANK al=<n> ... (valid rows by us_cold)
// bytes_equal / maxabs: final dst (after the product phase2) vs the product baseline dst at the same attend_len.
// part_equal: part_out/part_max/part_lse vs the old-kernel baseline of the SAME cs (na: no same-cs baseline built).
// us_*: median per-launch time of the phase-1 kernel (wall span of back-to-back launches on an unprofiled in-order queue, see span_us); hot = one KV buffer
// re-read, cold = KV rotated over >= 128 MB of distinct per-layer copies after a 256 MB flush copy.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "sdp_decode_multiq_v2_lgrf.cpp"

namespace {
sycl::queue* g_q = nullptr;
}
extern "C" void* laiath_get_active_queue_ptr(void) { return g_q; }

namespace bench {

constexpr int HD = 128, HEADQ = 16, HEADKV = 2;
constexpr double kBoundGBps = 572.75;
constexpr size_t kColdBytes = 160u << 20;     // distinct KV copies (>= 128 MB, RT-43)

struct Lcg {
    uint64_t s;
    uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s; }
    float normal() {
        double u1 = (double)next() / 18446744073709551615.0 + 1e-12, u2 = (double)next() / 18446744073709551615.0;
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2) * 0.0625);
    }
};
uint16_t bf16(float x) { uint32_t u; std::memcpy(&u, &x, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

struct Out { std::vector<float> dst, po, pm, pl; };

struct Ctx {
    sycl::queue& q;
    int attend = 0, page = 64, cs_n_blocks = 0, pool_pos = 0, ncopy = 0, reps = 7;   // reps = number of timed batches
    size_t pool_elems = 0;               // bf16 elements per K (or V) pool copy
    uint16_t *dk = nullptr, *dv = nullptr;   // ncopy contiguous copies each
    int32_t* dbt = nullptr;
    float *dq = nullptr, *dpo = nullptr, *dpm = nullptr, *dpl = nullptr, *ddst = nullptr;
    uint16_t* flush_a = nullptr; uint16_t* flush_b = nullptr; size_t flush_elems = 0;
    float scale = 0.088388347648318447f;
    Out base;                              // product baseline (old kernel, cs=128) with its dst
    Out base64;                            // old kernel cs=64 (part compare for cs=64 rows)
    bool have_base = false, have_base64 = false;
    std::vector<std::string> ranked_names; std::vector<double> ranked_cold;
    explicit Ctx(sycl::queue& qq) : q(qq) {}
};

double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? -1.0 : v[v.size() / 2]; }

// Per-launch time = wall span of `n` back-to-back launches on the in-order UNPROFILED queue (like the product queue) ending
// in one wait, divided by n. Event profiling of the product's own submit (queue::ext_oneapi_get_last_event) was tried first
// and returned 0.1-0.2 us for every kernel (not the kernel's event), so it is not used. A span is bounded below by the host
// submit cost (printed once as FLOOR); a row near the floor is submit-bound and not a device time.
constexpr int kHotN = 48;
double span_us(sycl::queue& q, int n, const std::function<void(int)>& fn) {
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) fn(i);
    q.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}

void flush(Ctx& c) { c.q.memcpy(c.flush_b, c.flush_a, c.flush_elems * 2).wait(); }

void read_out(Ctx& c, int chunk_num, Out& o) {
    o.dst.assign((size_t)HEADQ * HD, 0.f);
    o.po.assign((size_t)chunk_num * HEADQ * HD, 0.f);
    o.pm.assign((size_t)chunk_num * HEADQ, 0.f);
    o.pl.assign((size_t)chunk_num * HEADQ, 0.f);
    c.q.memcpy(o.dst.data(), c.ddst, o.dst.size() * 4);
    c.q.memcpy(o.po.data(), c.dpo, o.po.size() * 4);
    c.q.memcpy(o.pm.data(), c.dpm, o.pm.size() * 4);
    c.q.memcpy(o.pl.data(), c.dpl, o.pl.size() * 4).wait();
}

size_t bitdiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) { uint32_t x, y; std::memcpy(&x, &a[i], 4); std::memcpy(&y, &b[i], 4); n += x != y; }
    return n;
}
double maxabs(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double)std::fabs(a[i] - b[i])); return m;
}

// p1: launches phase 1 once on the given K/V pool pointers. Returns false (and sets why) on an exception.
bool run_variant(Ctx& c, const std::string& name, int cs, int wg_threads,
                 const std::function<void(const uint16_t*, const uint16_t*)>& p1, bool is_base, bool save_for_part) {
    const int chunk_num = (c.attend + cs - 1) / cs;
    auto p2 = [&] {
        submit_multiq_phase2_split_lgrf<1, HD, 8>(c.q, c.dpo, c.dpm, c.dpl, c.ddst, HEADQ, chunk_num);
    };
    try {
        // JIT + warm (hot, copy 0).
        for (int i = 0; i < 4; ++i) { p1(c.dk, c.dv); }
        c.q.wait_and_throw();
        std::vector<double> hot, cold, p2h;
        for (int i = 0; i < c.reps; ++i) hot.push_back(span_us(c.q, kHotN, [&](int) { p1(c.dk, c.dv); }));
        // numerics (copy 0 is the data every copy holds)
        p1(c.dk, c.dv); p2(); c.q.wait_and_throw();
        Out cur; read_out(c, chunk_num, cur);
        for (int i = 0; i < c.reps; ++i) p2h.push_back(span_us(c.q, kHotN, [&](int) { p2(); }));
        const int nrot = std::min(c.ncopy, 128);
        for (int i = 0; i < c.reps; ++i) {
            flush(c);
            cold.push_back(span_us(c.q, nrot, [&](int j) {
                const size_t off = (size_t)j * c.pool_elems;
                p1(c.dk + off, c.dv + off);
            }));
        }
        const double uh = median(hot), uc = median(cold);
        const double bytes = (double)c.attend * HEADKV * HD * 2 * 2;   // K + V rows actually attended
        const double gbps = bytes / (uc * 1e-6) / 1e9;
        std::string flag = gbps > kBoundGBps ? " INVALID hot-cache" : "";
        if (is_base) {
            c.base = cur; c.have_base = true;
            std::printf("VARIANT %s us_hot=%.2f us_cold=%.2f bytes_equal=1 maxabs=0 part_equal=1 p2_us_hot=%.2f GBPS=%.1f wg_threads=%d%s\n",
                        name.c_str(), uh, uc, median(p2h), gbps, wg_threads, flag.c_str());
        } else {
            const bool eq = c.have_base && bitdiff(cur.dst, c.base.dst) == 0;
            const double ma = c.have_base ? maxabs(cur.dst, c.base.dst) : -1.0;
            const char* pe = "na";
            const Out* pb = cs == 128 ? (c.have_base ? &c.base : nullptr) : (c.have_base64 ? &c.base64 : nullptr);
            if (pb) pe = (bitdiff(cur.po, pb->po) + bitdiff(cur.pm, pb->pm) + bitdiff(cur.pl, pb->pl) == 0) ? "1" : "0";
            std::printf("VARIANT %s us_hot=%.2f us_cold=%.2f bytes_equal=%d maxabs=%.3e part_equal=%s p2_us_hot=%.2f GBPS=%.1f wg_threads=%d%s\n",
                        name.c_str(), uh, uc, eq ? 1 : 0, ma, pe, median(p2h), gbps, wg_threads, flag.c_str());
            if (flag.empty()) { c.ranked_names.push_back(name); c.ranked_cold.push_back(uc); }
        }
        if (is_base) { c.ranked_names.push_back(name); c.ranked_cold.push_back(uc); }
        if (save_for_part) { c.base64 = cur; c.have_base64 = true; }
        std::fflush(stdout);
        return true;
    } catch (const sycl::exception& e) {
        std::printf("VARIANT %s INVALID (%s)\n", name.c_str(), e.what());
    } catch (const std::exception& e) {
        std::printf("VARIANT %s INVALID (%s)\n", name.c_str(), e.what());
    }
    std::fflush(stdout);
    return false;
}

template <int QHPT, int NS, int CS, int TB>
void fast_variant(Ctx& c, const std::string& only) {
    constexpr int Q_AXIS = 1 * (HEADQ / HEADKV);
    constexpr int AG = Q_AXIS / QHPT;
    char nm[96];
    std::snprintf(nm, sizeof nm, "al%d_fast_q%d_s%d_tb%d_cs%d", c.attend, QHPT, NS, TB, CS);
    if (!only.empty() && std::string(nm).find(only) == std::string::npos) return;
    const int chunk_num = (c.attend + CS - 1) / CS;
    run_variant(c, nm, CS, NS * AG,
        [&](const uint16_t* k, const uint16_t* v) {
            submit_mq_fast_phase1<HD, HEADQ, HEADKV, 1, QHPT, NS, CS, TB, false, 0>(
                c.q, c.dq, k, v, c.dbt, c.page, c.dpo, c.dpm, c.dpl, c.attend, chunk_num, c.scale);
        }, false, false);
}

template <int QHPT, int SPB, int CS>
void old_variant(Ctx& c, const std::string& label, bool is_base) {
    constexpr int AG = (HEADQ / HEADKV) / QHPT;
    char nm[96];
    std::snprintf(nm, sizeof nm, "al%d_%s_q%d_cs%d", c.attend, label.c_str(), QHPT, CS);
    const int chunk_num = (c.attend + CS - 1) / CS;
    run_variant(c, nm, CS, (CS / SPB) * AG,
        [&](const uint16_t* k, const uint16_t* v) {
            submit_multiq_v2_lgrf_phase1<HD, HEADQ, HEADKV, 1, QHPT, SPB, CS, true>(
                c.q, c.dq, nullptr, nullptr, k, v, c.dbt, c.page, c.dpo, c.dpm, c.dpl, c.attend, chunk_num, c.scale, 0, 0);
        }, is_base, CS == 64);
}

#define V(Q, N, C, T) fast_variant<Q, N, C, T>(c, only);
#define TBS(Q, N, C) V(Q, N, C, 8) V(Q, N, C, 4) V(Q, N, C, 2)
#define NSS(Q, C) TBS(Q, 4, C) TBS(Q, 8, C)
#define QS(C) NSS(8, C) NSS(4, C) NSS(2, C)

bool setup(Ctx& c, int attend) {
    c.attend = attend;
    const int n_blocks = (attend + c.page - 1) / c.page;
    c.pool_pos = n_blocks * c.page;
    c.pool_elems = (size_t)c.pool_pos * HEADKV * HD;
    c.ncopy = (int)std::max<size_t>(4, (kColdBytes + c.pool_elems * 4 - 1) / (c.pool_elems * 4));
    auto& q = c.q;
    std::vector<uint16_t> hk(c.pool_elems), hv(c.pool_elems);
    Lcg rk{0x1234'5678u ^ (uint64_t)attend}, rv{0x9abc'def0u ^ (uint64_t)attend};
    // scrambled block table
    std::vector<int32_t> bt(n_blocks);
    for (int i = 0; i < n_blocks; ++i) bt[i] = i;
    Lcg rb{0xDEADBEEFu ^ (uint64_t)attend};
    for (int i = n_blocks - 1; i > 0; --i) std::swap(bt[i], bt[(int)(rb.next() % (uint64_t)(i + 1))]);
    std::vector<uint16_t> kq(c.pool_elems), vq(c.pool_elems);
    const size_t per_page = (size_t)c.page * HEADKV * HD;
    for (size_t i = 0; i < c.pool_elems; ++i) { kq[i] = bf16(rk.normal()); vq[i] = bf16(rv.normal()); }
    for (int lp = 0; lp < n_blocks; ++lp) {
        std::memcpy(&hk[(size_t)bt[lp] * per_page], &kq[(size_t)lp * per_page], per_page * 2);
        std::memcpy(&hv[(size_t)bt[lp] * per_page], &vq[(size_t)lp * per_page], per_page * 2);
    }
    std::vector<float> hq((size_t)HEADQ * HD);
    Lcg rq{0xABCD1000u ^ (uint64_t)attend};
    for (auto& x : hq) x = rq.normal();
    c.dk = sycl::malloc_device<uint16_t>(c.pool_elems * c.ncopy, q);
    c.dv = sycl::malloc_device<uint16_t>(c.pool_elems * c.ncopy, q);
    c.dbt = sycl::malloc_device<int32_t>(n_blocks, q);
    c.dq = sycl::malloc_device<float>(hq.size(), q);
    const size_t maxchunks = 64;
    c.dpo = sycl::malloc_device<float>(maxchunks * HEADQ * HD, q);
    c.dpm = sycl::malloc_device<float>(maxchunks * HEADQ, q);
    c.dpl = sycl::malloc_device<float>(maxchunks * HEADQ, q);
    c.ddst = sycl::malloc_device<float>((size_t)HEADQ * HD, q);
    c.flush_elems = (size_t)128u << 20;   // 256 MB of u16
    c.flush_a = sycl::malloc_device<uint16_t>(c.flush_elems, q);
    c.flush_b = sycl::malloc_device<uint16_t>(c.flush_elems, q);
    if (!c.dk || !c.dv || !c.dbt || !c.dq || !c.dpo || !c.flush_a || !c.flush_b) return false;
    q.memcpy(c.dbt, bt.data(), n_blocks * 4);
    q.memcpy(c.dq, hq.data(), hq.size() * 4);
    q.memcpy(c.dk, hk.data(), c.pool_elems * 2);
    q.memcpy(c.dv, hv.data(), c.pool_elems * 2);
    q.memset(c.flush_a, 0x5a, c.flush_elems * 2);
    q.wait();
    for (int i = 1; i < c.ncopy; ++i) {
        q.memcpy(c.dk + (size_t)i * c.pool_elems, c.dk, c.pool_elems * 2);
        q.memcpy(c.dv + (size_t)i * c.pool_elems, c.dv, c.pool_elems * 2);
    }
    q.wait();
    return true;
}
void teardown(Ctx& c) {
    for (void* p : {(void*)c.dk, (void*)c.dv, (void*)c.dbt, (void*)c.dq, (void*)c.dpo, (void*)c.dpm, (void*)c.dpl,
                    (void*)c.ddst, (void*)c.flush_a, (void*)c.flush_b})
        if (p) sycl::free(p, c.q);
    c.dk = c.dv = nullptr; c.dbt = nullptr; c.dq = c.dpo = c.dpm = c.dpl = c.ddst = nullptr; c.flush_a = c.flush_b = nullptr;
    c.have_base = c.have_base64 = false; c.ranked_names.clear(); c.ranked_cold.clear();
}

void rank(Ctx& c) {
    std::vector<size_t> idx(c.ranked_names.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return c.ranked_cold[a] < c.ranked_cold[b]; });
    std::printf("RANK al=%d (valid rows by us_cold, INVALID rows excluded)\n", c.attend);
    for (size_t i = 0; i < std::min<size_t>(idx.size(), 8); ++i)
        std::printf("RANK al=%d #%zu %s us_cold=%.2f\n", c.attend, i + 1, c.ranked_names[idx[i]].c_str(), c.ranked_cold[idx[i]]);
}

}  // namespace bench

int main(int argc, char** argv) {
    std::vector<int> als = {1024, 1140, 1280, 4096};
    int reps = 7;
    bool selftest = false;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--al=", 0) == 0) {
            als.clear();
            for (size_t p = 5; p < a.size();) { size_t e = a.find(',', p); if (e == std::string::npos) e = a.size(); als.push_back(std::atoi(a.substr(p, e - p).c_str())); p = e + 1; }
        } else if (a.rfind("--reps=", 0) == 0) reps = std::atoi(a.c_str() + 7);
        else if (a.rfind("--only=", 0) == 0) only = a.substr(7);
        else if (a == "--selftest") selftest = true;
    }
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    g_q = &q;
    auto dev = q.get_device();
#ifdef BENCH_GRF_MODE
    const char* grf = BENCH_GRF_MODE;
#else
    const char* grf = "jit";
#endif
    std::printf("DEVICE name=\"%s\" max_compute_units=%u max_work_group_size=%zu local_mem_bytes=%zu grf_mode=%s\n",
                dev.get_info<sycl::info::device::name>().c_str(), (unsigned)dev.get_info<sycl::info::device::max_compute_units>(),
                dev.get_info<sycl::info::device::max_work_group_size>(), (size_t)dev.get_info<sycl::info::device::local_mem_size>(), grf);
    bench::Ctx c(q);
    c.reps = reps;
    {   // submit floor: n back-to-back no-op single_task launches
        std::vector<double> f;
        for (int i = 0; i < 7; ++i) f.push_back(bench::span_us(q, 64, [&](int) { q.single_task([] {}); }));
        std::printf("FLOOR submit_us=%.2f (rows near this value are submit-bound, not device time)\n", bench::median(f));
    }
    if (selftest) {
        if (!bench::setup(c, 1140)) { std::printf("SELFTEST FAIL setup\n"); return 2; }
        // QHPT=2 NSPLIT=64 TB=2 cs=128: AG=4 -> WG = 256 threads and SLM = 4*63*2*128*4 B = 258 KB (> 128 KB local memory).
        const int chunk_num = (1140 + 127) / 128;
        bool ok = bench::run_variant(c, "selftest_invalid_q2_s64_tb2_cs128", 128, 64 * 4,
            [&](const uint16_t* k, const uint16_t* v) {
                submit_mq_fast_phase1<128, 16, 2, 1, 2, 64, 128, 2, false, 0>(c.q, c.dq, k, v, c.dbt, c.page, c.dpo, c.dpm, c.dpl, c.attend, chunk_num, c.scale);
            }, false, false);
        std::printf("SELFTEST invalid_variant_reported_invalid=%d\n", ok ? 0 : 1);
        bench::teardown(c);
        return ok ? 1 : 0;
    }
    for (int al : als) {
        if (!bench::setup(c, al)) { std::printf("setup failed al=%d\n", al); return 2; }
        std::printf("== attend_len=%d chunk_num(cs128)=%d ncopy=%d (cold set %.0f MB)\n", al, (al + 127) / 128, c.ncopy,
                    (double)c.ncopy * c.pool_elems * 4 / 1048576.0);
        bench::old_variant<2, 128, 128>(c, "BASE_old", true);              // product config at cs=128
        bench::old_variant<2, 64, 64>(c, "old", false);                    // old kernel at cs=64 (part-compare base for cs=64)
        bench::old_variant<4, 128, 128>(c, "old", false);
        bench::old_variant<8, 128, 128>(c, "old", false);
        bench::QS(128) bench::QS(64)
        bench::rank(c);
        bench::teardown(c);
    }
    return 0;
}
