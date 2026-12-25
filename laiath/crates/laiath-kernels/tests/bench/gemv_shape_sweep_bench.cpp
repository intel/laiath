// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// WP-R5-E / E2: standalone decode GEMV config sweep for MiniCPM5-2B (Q4_K SoA m=1 and Q6_K SoA m=1).
// Not built by cargo. The product kernel TU is INCLUDED (no product edit):
//   Q4K  q4kk::submit<BPR,KS,RPT,RG> (esimd_dequant_matvec.cpp:4770) swept directly (equivalent to -DQ4K_CFG_* per shape);
//        product config = q4kk::launch (macros Q4K_CFG_6144_2048 / _2048_2048 / _2048_6144 defaults, :4784-4792)
//   Q6K  fallback = extern "C" laiath_esimd_dequant_matvec_q6_k_soa_aosparity (ungated shapes run the aosparity kernel)
//        candidates = submit_q6k_soa_m1_ksplit<BPR,KS> KS in {1,2,4,8} (:595)
// Build (box, oneAPI env sourced):
//   icpx -fsycl -O2 -fno-associative-math -fno-reciprocal-math -ffp-contract=off -fsycl-targets=spir64 \
//        -fsycl-device-code-split=per_kernel -I laiath/crates/laiath-kernels/sycl \
//        laiath/crates/laiath-kernels/tests/bench/gemv_shape_sweep_bench.cpp -o gemv_sweep
// Run:  ./gemv_sweep [--reps=7] [--only=<substr>] [--vocab=130560]      full sweep (E2)
//       ./gemv_sweep --selftest                                           one deliberately invalid variant (RT-51)
// Output:
//   DEVICE name=<> max_compute_units=<> max_work_group_size=<> local_mem_bytes=<>
//   VARIANT <name> us_hot=<> us_cold=<> bytes_equal=<0|1> maxabs=<> scaled=<> GBPS=<cold> GBPS_hot=<> [INVALID hot-cache]
//   VARIANT <name> INVALID (<reason>)
//   RANK <shape> ... (valid rows by us_cold)
// us_*: median per-launch time (wall span of back-to-back launches on an unprofiled in-order queue, see span_us). hot = one weight copy re-read; cold = weights
// rotated over >= 128 MB of distinct copies after a 256 MB flush copy. GBPS = weight+input bytes / us_cold;
// above 572.75 the row is INVALID hot-cache (RT-43). bytes_equal / maxabs / scaled compare the f32 output with the product
// config of the same shape (Q4K: q4kk::launch; Q6K: the fallback). scaled = max |d| / (|ref| + 1e-3 * row_rms) (RT-46).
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

namespace {
sycl::queue* g_q = nullptr;
}
sycl::queue& get_queue() { return *g_q; }
extern "C" bool laiath_queue_profiling_active(void) { return false; }   // bench queue is unprofiled (like the product)

#include "esimd_dequant_matvec.cpp"

namespace bench {

constexpr double kBoundGBps = 572.75;
constexpr size_t kColdBytes = 160u << 20;

struct Lcg {
    uint64_t s;
    uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s; }
    float unit() { return (float)(next() >> 40) / (float)(1u << 24); }
    uint8_t byte() { return (uint8_t)(next() >> 33); }
};

double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? -1.0 : v[v.size() / 2]; }

struct Common {
    sycl::queue& q;
    int reps = 7;   // number of timed batches
    std::string only;
    uint16_t* flush_a = nullptr; uint16_t* flush_b = nullptr;
    size_t flush_elems = (size_t)128u << 20;
    explicit Common(sycl::queue& qq) : q(qq) {
        flush_a = sycl::malloc_device<uint16_t>(flush_elems, q);
        flush_b = sycl::malloc_device<uint16_t>(flush_elems, q);
        q.memset(flush_a, 0x5a, flush_elems * 2).wait();
    }
    void flush() { q.memcpy(flush_b, flush_a, flush_elems * 2).wait(); }
};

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

// One shape's data: nrows x ncols, `ncopy` weight copies, input, output, host reference (product config output).
struct Shape {
    std::string tag;
    int nrows = 0, ncols = 0, ncopy = 0;
    double bytes = 0;                 // weight + input bytes per launch
    float *din = nullptr, *dout = nullptr;
    std::vector<float> ref; bool have_ref = false;
    std::vector<std::string> rn; std::vector<double> rc;
};

// launch(copy): submit one kernel for weight copy `copy`. Returns via exceptions on invalid launches.
bool variant(Common& c, Shape& s, const std::string& name, bool is_ref, const std::function<void(int)>& launch) {
    if (!c.only.empty() && name.find(c.only) == std::string::npos && !is_ref) return true;
    try {
        for (int i = 0; i < 4; ++i) launch(0);
        c.q.wait_and_throw();
        std::vector<double> hot, cold;
        for (int i = 0; i < c.reps; ++i) hot.push_back(span_us(c.q, kHotN, [&](int) { launch(0); }));
        std::vector<float> cur(s.nrows);
        launch(0);
        c.q.memcpy(cur.data(), s.dout, (size_t)s.nrows * 4).wait();
        const int nrot = std::min(s.ncopy, 128);
        for (int i = 0; i < c.reps; ++i) {
            c.flush();
            cold.push_back(span_us(c.q, nrot, [&](int j) { launch(j); }));
        }
        const double uh = median(hot), uc = median(cold);
        const double gc = s.bytes / (uc * 1e-6) / 1e9, gh = s.bytes / (uh * 1e-6) / 1e9;
        if (is_ref) { s.ref = cur; s.have_ref = true; }
        size_t nbd = 0; double ma = 0, sc = 0;
        if (s.have_ref) {
            double rms = 0;
            for (float v : s.ref) rms += (double)v * v;
            rms = std::sqrt(rms / s.ref.size());
            for (size_t i = 0; i < cur.size(); ++i) {
                uint32_t a, b; std::memcpy(&a, &cur[i], 4); std::memcpy(&b, &s.ref[i], 4); nbd += a != b;
                const double d = std::fabs((double)cur[i] - s.ref[i]);
                ma = std::max(ma, d);
                sc = std::max(sc, d / (std::fabs((double)s.ref[i]) + 1e-3 * rms));
            }
        }
        const bool inv = gc > kBoundGBps;
        std::printf("VARIANT %s us_hot=%.2f us_cold=%.2f bytes_equal=%d maxabs=%.3e scaled=%.3e GBPS=%.1f GBPS_hot=%.1f%s\n",
                    name.c_str(), uh, uc, nbd == 0 ? 1 : 0, ma, sc, gc, gh, inv ? " INVALID hot-cache" : "");
        if (!inv) { s.rn.push_back(name); s.rc.push_back(uc); }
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

void rank(Shape& s) {
    std::vector<size_t> idx(s.rn.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return s.rc[a] < s.rc[b]; });
    std::printf("RANK %s (valid rows by us_cold, INVALID rows excluded)\n", s.tag.c_str());
    for (size_t i = 0; i < std::min<size_t>(idx.size(), 8); ++i)
        std::printf("RANK %s #%zu %s us_cold=%.2f\n", s.tag.c_str(), i + 1, s.rn[idx[i]].c_str(), s.rc[idx[i]]);
}

void alloc_io(Common& c, Shape& s, Lcg& r) {
    std::vector<float> in(s.ncols);
    for (auto& x : in) x = 2.0f * r.unit() - 1.0f;
    s.din = sycl::malloc_device<float>(s.ncols, c.q);
    s.dout = sycl::malloc_device<float>(s.nrows, c.q);
    c.q.memcpy(s.din, in.data(), (size_t)s.ncols * 4).wait();
    c.q.memset(s.dout, 0, (size_t)s.nrows * 4).wait();
}
void free_io(Common& c, Shape& s) { sycl::free(s.din, c.q); sycl::free(s.dout, c.q); }

// ---------------- Q4_K ----------------
struct Q4W { sycl::half *d, *dmin; uint8_t *sc, *qs; size_t plane; };

Q4W q4_alloc(Common& c, Shape& s, Lcg& r) {
    const int bpr = s.ncols / 256;
    Q4W w; w.plane = (size_t)s.nrows * bpr;
    s.bytes = (double)w.plane * (2 + 2 + 12 + 128) + (double)s.ncols * 4;
    s.ncopy = (int)std::max<size_t>(4, (kColdBytes + (size_t)(w.plane * 144) - 1) / (w.plane * 144));
    w.d = sycl::malloc_device<sycl::half>(w.plane * s.ncopy, c.q);
    w.dmin = sycl::malloc_device<sycl::half>(w.plane * s.ncopy, c.q);
    w.sc = sycl::malloc_device<uint8_t>(w.plane * 12 * s.ncopy, c.q);
    w.qs = sycl::malloc_device<uint8_t>(w.plane * 128 * s.ncopy, c.q);
    std::vector<sycl::half> hd(w.plane), hm(w.plane);
    std::vector<uint8_t> hs(w.plane * 12), hq(w.plane * 128);
    for (size_t i = 0; i < w.plane; ++i) { hd[i] = sycl::half(0.003f + 0.012f * r.unit()); hm[i] = sycl::half(0.001f + 0.006f * r.unit()); }
    for (auto& b : hs) b = r.byte();
    for (auto& b : hq) b = r.byte();
    c.q.memcpy(w.d, hd.data(), w.plane * 2); c.q.memcpy(w.dmin, hm.data(), w.plane * 2);
    c.q.memcpy(w.sc, hs.data(), hs.size()); c.q.memcpy(w.qs, hq.data(), hq.size()).wait();
    for (int i = 1; i < s.ncopy; ++i) {
        c.q.memcpy(w.d + i * w.plane, w.d, w.plane * 2); c.q.memcpy(w.dmin + i * w.plane, w.dmin, w.plane * 2);
        c.q.memcpy(w.sc + i * w.plane * 12, w.sc, w.plane * 12); c.q.memcpy(w.qs + i * w.plane * 128, w.qs, w.plane * 128);
    }
    c.q.wait();
    return w;
}
void q4_free(Common& c, Q4W& w) { sycl::free(w.d, c.q); sycl::free(w.dmin, c.q); sycl::free(w.sc, c.q); sycl::free(w.qs, c.q); }

template <int BPR, int KS, int RPT, int RG>
void q4_one(Common& c, Shape& s, Q4W& w) {
    char nm[96];
    std::snprintf(nm, sizeof nm, "q4k_%dx%d_ks%d_rpt%d_rg%d", s.nrows, s.ncols, KS, RPT, RG);
    variant(c, s, nm, false, [&](int k) {
        q4kk::submit<BPR, KS, RPT, RG>(c.q, w.d + k * w.plane, w.dmin + k * w.plane, w.sc + k * w.plane * 12,
                                       w.qs + k * w.plane * 128, s.din, s.dout, s.nrows);
    });
}
#define Q4V(B, K, P, G) q4_one<B, K, P, G>(c, s, w);
#define Q4G(B, K, P) Q4V(B, K, P, 1) Q4V(B, K, P, 2) Q4V(B, K, P, 4)
#define Q4P(B, K) Q4G(B, K, 2) Q4G(B, K, 4) Q4G(B, K, 8)
#define Q4K_ALL(B) Q4P(B, 2) Q4P(B, 4) Q4P(B, 8)

// WP-R6-Q4K: PF (qs blocks in flight ahead) sweep of the product row body at the product KS/RPT/RG (EXACT: same tree as v1).
template <int BPR, int KS, int RPT, int RG, int PF>
void q4_pf(Common& c, Shape& s, Q4W& w) {
    char nm[96];
    std::snprintf(nm, sizeof nm, "q4k_%dx%d_ks%d_rpt%d_rg%d_pf%d_v2", s.nrows, s.ncols, KS, RPT, RG, PF);
    variant(c, s, nm, false, [&](int k) {
        q4kk::submit<BPR, KS, RPT, RG, PF>(c.q, w.d + k * w.plane, w.dmin + k * w.plane, w.sc + k * w.plane * 12,
                                              w.qs + k * w.plane * 128, s.din, s.dout, s.nrows);
    });
}
template <int BPR> void q4_pf_all(Common&, Shape&, Q4W&);
template <> void q4_pf_all<8>(Common& c, Shape& s, Q4W& w) {
    if (s.nrows == 6144) { q4_pf<8,2,2,1,1>(c,s,w); q4_pf<8,2,2,1,2>(c,s,w); q4_pf<8,2,2,1,3>(c,s,w); q4_pf<8,2,2,1,4>(c,s,w); }
    else { q4_pf<8,2,4,2,1>(c,s,w); q4_pf<8,2,4,2,2>(c,s,w); q4_pf<8,2,4,2,3>(c,s,w); q4_pf<8,2,4,2,4>(c,s,w); }
}
template <> void q4_pf_all<24>(Common& c, Shape& s, Q4W& w) {
    q4_pf<24,4,2,1,1>(c,s,w); q4_pf<24,4,2,1,2>(c,s,w); q4_pf<24,4,2,1,3>(c,s,w); q4_pf<24,4,2,1,6>(c,s,w);
}

template <int BPR>
void q4_shape(Common& c, int nrows, int ncols, Lcg& r) {
    Shape s; s.nrows = nrows; s.ncols = ncols;
    char tag[48]; std::snprintf(tag, sizeof tag, "q4k_%dx%d", nrows, ncols); s.tag = tag;
    alloc_io(c, s, r);
    Q4W w = q4_alloc(c, s, r);
    std::printf("== %s ncopy=%d (cold set %.0f MB) bytes/launch=%.0f\n", tag, s.ncopy, (double)s.ncopy * w.plane * 144 / 1048576.0, s.bytes);
    variant(c, s, std::string("BASE_cfg_") + tag, true, [&](int k) {
        const bool ok = q4kk::launch(c.q, w.d + k * w.plane, w.dmin + k * w.plane, w.sc + k * w.plane * 12,
                                     w.qs + k * w.plane * 128, s.din, s.dout, s.nrows, s.ncols);
        if (!ok) throw std::runtime_error("q4kk::launch declined the shape");
    });
    q4_pf_all<BPR>(c, s, w);   // PF sweep (r6 Q4K); the r5 KS/RPT/RG grid is Q4K_ALL(BPR) (add back for a full re-sweep)
    rank(s);
    q4_free(c, w); free_io(c, s);
}

// ---------------- Q6_K ----------------
struct Q6W { uint8_t *ql, *qh; int8_t* sc; sycl::half* d; size_t plane; };

Q6W q6_alloc(Common& c, Shape& s, Lcg& r) {
    const int bpr = s.ncols / 256;
    Q6W w; w.plane = (size_t)s.nrows * bpr;
    s.bytes = (double)w.plane * (128 + 64 + 16 + 2) + (double)s.ncols * 4;
    s.ncopy = (int)std::max<size_t>(4, (kColdBytes + (size_t)(w.plane * 210) - 1) / (w.plane * 210));
    w.ql = sycl::malloc_device<uint8_t>(w.plane * 128 * s.ncopy, c.q);
    w.qh = sycl::malloc_device<uint8_t>(w.plane * 64 * s.ncopy, c.q);
    w.sc = sycl::malloc_device<int8_t>(w.plane * 16 * s.ncopy, c.q);
    w.d = sycl::malloc_device<sycl::half>(w.plane * s.ncopy, c.q);
    std::vector<uint8_t> hl(w.plane * 128), hh(w.plane * 64);
    std::vector<int8_t> hs(w.plane * 16);
    std::vector<sycl::half> hd(w.plane);
    for (auto& b : hl) b = r.byte();
    for (auto& b : hh) b = r.byte();
    for (auto& b : hs) b = (int8_t)(((int)(r.byte() % 64)) - 32);
    for (auto& b : hd) b = sycl::half(0.0004f + 0.002f * r.unit());
    c.q.memcpy(w.ql, hl.data(), hl.size()); c.q.memcpy(w.qh, hh.data(), hh.size());
    c.q.memcpy(w.sc, hs.data(), hs.size()); c.q.memcpy(w.d, hd.data(), w.plane * 2).wait();
    for (int i = 1; i < s.ncopy; ++i) {
        c.q.memcpy(w.ql + i * w.plane * 128, w.ql, w.plane * 128); c.q.memcpy(w.qh + i * w.plane * 64, w.qh, w.plane * 64);
        c.q.memcpy(w.sc + i * w.plane * 16, w.sc, w.plane * 16); c.q.memcpy(w.d + i * w.plane, w.d, w.plane * 2);
    }
    c.q.wait();
    return w;
}
void q6_free(Common& c, Q6W& w) { sycl::free(w.ql, c.q); sycl::free(w.qh, c.q); sycl::free(w.sc, c.q); sycl::free(w.d, c.q); }

template <int BPR, int KS>
void q6_one(Common& c, Shape& s, Q6W& w) {
    char nm[96];
    std::snprintf(nm, sizeof nm, "q6k_%dx%d_ksplit_ks%d", s.nrows, s.ncols, KS);
    variant(c, s, nm, false, [&](int k) {
        submit_q6k_soa_m1_ksplit<BPR, KS>(c.q, w.ql + k * w.plane * 128, w.qh + k * w.plane * 64, w.sc + k * w.plane * 16,
                                          w.d + k * w.plane, s.din, s.dout, s.nrows);
    });
}

template <int BPR>
void q6_shape(Common& c, int nrows, int ncols, Lcg& r) {
    Shape s; s.nrows = nrows; s.ncols = ncols;
    char tag[48]; std::snprintf(tag, sizeof tag, "q6k_%dx%d", nrows, ncols); s.tag = tag;
    alloc_io(c, s, r);
    Q6W w = q6_alloc(c, s, r);
    std::printf("== %s ncopy=%d (cold set %.0f MB) bytes/launch=%.0f\n", tag, s.ncopy, (double)s.ncopy * w.plane * 210 / 1048576.0, s.bytes);
    variant(c, s, std::string("BASE_fallback_") + tag, true, [&](int k) {
        const int rc = laiath_esimd_dequant_matvec_q6_k_soa_aosparity(w.ql + k * w.plane * 128, w.qh + k * w.plane * 64,
            w.sc + k * w.plane * 16, w.d + k * w.plane, s.din, s.dout, s.nrows, s.ncols);
        if (rc != 0) throw std::runtime_error("q6k fallback rc != 0");
    });
    q6_one<BPR, 1>(c, s, w); q6_one<BPR, 2>(c, s, w); q6_one<BPR, 4>(c, s, w); q6_one<BPR, 8>(c, s, w);
    rank(s);
    q6_free(c, w); free_io(c, s);
}

}  // namespace bench

int main(int argc, char** argv) {
    int reps = 7, vocab = 130560;
    bool selftest = false;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--reps=", 0) == 0) reps = std::atoi(a.c_str() + 7);
        else if (a.rfind("--only=", 0) == 0) only = a.substr(7);
        else if (a.rfind("--vocab=", 0) == 0) vocab = std::atoi(a.c_str() + 8);
        else if (a == "--selftest") selftest = true;
    }
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    g_q = &q;
    auto dev = q.get_device();
    std::printf("DEVICE name=\"%s\" max_compute_units=%u max_work_group_size=%zu local_mem_bytes=%zu\n",
                dev.get_info<sycl::info::device::name>().c_str(), (unsigned)dev.get_info<sycl::info::device::max_compute_units>(),
                dev.get_info<sycl::info::device::max_work_group_size>(), (size_t)dev.get_info<sycl::info::device::local_mem_size>());
    bench::Common c(q);
    c.reps = reps; c.only = only;
    {   // submit floor: n back-to-back no-op single_task launches
        std::vector<double> f;
        for (int i = 0; i < 7; ++i) f.push_back(bench::span_us(q, 64, [&](int) { q.single_task([] {}); }));
        std::printf("FLOOR submit_us=%.2f (rows near this value are submit-bound, not device time)\n", bench::median(f));
    }
    bench::Lcg r{0x5EED5EEDull};
    if (selftest) {
        bench::Shape s; s.nrows = 2048; s.ncols = 2048; s.tag = "selftest";
        bench::alloc_io(c, s, r);
        bench::Q4W w = bench::q4_alloc(c, s, r);
        // KS=8, RPT=2, RG=1024: WG = 8192 threads (above any device limit), 2048 rows per WG.
        bool ok = bench::variant(c, s, "selftest_invalid_ks8_rpt2_rg1024", false, [&](int k) {
            q4kk::submit<8, 8, 2, 1024>(c.q, w.d + k * w.plane, w.dmin + k * w.plane, w.sc + k * w.plane * 12,
                                        w.qs + k * w.plane * 128, s.din, s.dout, s.nrows);
        });
        std::printf("SELFTEST invalid_variant_reported_invalid=%d\n", ok ? 0 : 1);
        return ok ? 1 : 0;
    }
    bench::q4_shape<8>(c, 6144, 2048, r);
    bench::q4_shape<8>(c, 2048, 2048, r);
    bench::q4_shape<24>(c, 2048, 6144, r);
    bench::q6_shape<24>(c, 2048, 6144, r);
    bench::q6_shape<8>(c, vocab, 2048, r);
    return 0;
}
