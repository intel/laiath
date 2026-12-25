// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// KD5 standalone ULT + microbench for the Q5_K (ggml 13) / Q8_0 (ggml 8) MoE
// expert kernels by expert id in sycl/esimd_moe_batched.cpp:
//   laiath_esimd_moe_q5k_q80_matvec_byid    (decode, M = 1 per pair, f32 I/O)
//   laiath_esimd_moe_q5k_q80_chunked_bf16io (prefill grouped GEMM, DPAS, bf16 I/O)
//
// Build (Linux, oneAPI sourced; from laiath/crates/laiath-kernels):
//   JIT: icpx -fsycl -O2 -std=c++17 -I sycl tests/sycl_ult/q5k_q80_moe_ult.cpp -o q5k_q80_moe_ult
//   AOT: icpx -fsycl -O2 -std=c++17 -I sycl -fsycl-targets=spir64_gen \
//          -Xs "-device ptl -options -doubleGRF" tests/sycl_ult/q5k_q80_moe_ult.cpp -o q5k_q80_moe_ult_aot
//   negative control (must FAIL to compile on the static_assert):
//        icpx -fsycl -fsyntax-only -std=c++17 -I sycl -DLAIATH_Q58_NEGATIVE_CONTROL tests/sycl_ult/q5k_q80_moe_ult.cpp
// Run: ./q5k_q80_moe_ult [--bench]     exit 0 = all checks PASS
//
// Inkling-2 layers 20-23 shapes (GGUF): ffn_gate_up_exps Q5_K nrows 2304
// (fused 2 x 1152) x ncols 2304, ffn_down_exps Q8_0 nrows 2304 x ncols 1152.
// Checks: one-hot exactness vs the ggml f32 dequant (Q8_0 bit-exact; Q5_K
// within one rounding), random shapes vs an f64 oracle (cos >= 0.9999), bad
// ids -> 0, scale == fl(null * s), prefill tails nt in {1,15,16,17,37}, nt = 0,
// C-ORDER (re-chunk and slot move bit-identical), R2R 4x bit-identical, -4.
#include "../../sycl/esimd_moe_batched.cpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

sycl::queue& get_queue() {
    static sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    return q;
}

namespace ult {

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

static float h2f(const uint8_t* p) { uint16_t b; std::memcpy(&b, p, 2); return (float)sycl::bit_cast<sycl::half>(b); }
static void f2h(uint8_t* p, float f) { uint16_t b = sycl::bit_cast<uint16_t>(sycl::half(f)); std::memcpy(p, &b, 2); }
static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ggml get_scale_min_k4
static void scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// Q5_K element: returns d1, m1, q so that w = d1*q - m1 (ggml dequantize_row_q5_K)
static void q5k_elem(const uint8_t* blk, int k, float& d1, float& m1, int& qv) {
    const float d = h2f(blk), dmin = h2f(blk + 2);
    const int c = k / 32, l = k % 32;
    int sc, mn; scale_min(c, blk + 4, sc, mn);
    d1 = d * sc; m1 = dmin * mn;
    qv = ((blk[48 + 32 * (c >> 1) + l] >> (4 * (c & 1))) & 0xF) | (((blk[16 + l] >> c) & 1) << 4);
}

struct Experts {
    int dtype, n_experts, nrows, ncols; long long stride; std::vector<uint8_t> w;
    long long row_bytes() const { return dtype == 13 ? (long long)ncols / 256 * 176 : (long long)ncols / 32 * 34; }
    const uint8_t* row(int e, int r) const { return w.data() + e * stride + r * row_bytes(); }
    // ggml f32 dequant of one row (d1*q - m1 rounded as ggml: two roundings)
    void deq_row(int e, int r, float* out) const {
        const uint8_t* p = row(e, r);
        if (dtype == 13) {
            for (int k = 0; k < ncols; k++) {
                float d1, m1; int qv; q5k_elem(p + (k / 256) * 176, k % 256, d1, m1, qv);
                volatile float t = d1 * (float)qv; out[k] = t - m1;
            }
        } else {
            for (int k = 0; k < ncols; k++) {
                const uint8_t* b = p + (k / 32) * 34;
                out[k] = h2f(b) * (float)(int8_t)b[2 + k % 32];
            }
        }
    }
};
static Experts make_random(std::mt19937& rng, int dtype, int ne, int nrows, int ncols) {
    Experts E{dtype, ne, nrows, ncols, 0, {}};
    E.stride = (long long)nrows * E.row_bytes();
    E.w.resize((size_t)ne * E.stride);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dd(0.5e-3f, 4e-3f);
    for (int e = 0; e < ne; e++) for (int r = 0; r < nrows; r++) {
        uint8_t* p = E.w.data() + e * E.stride + r * E.row_bytes();
        if (dtype == 13) {
            for (int b = 0; b < ncols / 256; b++) {
                uint8_t* q = p + b * 176;
                f2h(q, dd(rng)); f2h(q + 2, dd(rng));
                for (int j = 4; j < 176; j++) q[j] = (uint8_t)byte(rng);
            }
        } else {
            for (int b = 0; b < ncols / 32; b++) {
                uint8_t* q = p + b * 34;
                f2h(q, dd(rng));
                for (int j = 2; j < 34; j++) q[j] = (uint8_t)byte(rng);
            }
        }
    }
    return E;
}

static double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    if (aa == 0 && bb == 0) return 1.0;
    return ab / std::sqrt(aa * bb + 1e-300);
}

template<class T> static T* dev(sycl::queue& q, const std::vector<T>& h) {
    T* p = sycl::malloc_device<T>(h.size() ? h.size() : 1, q);
    if (!h.empty()) q.memcpy(p, h.data(), h.size() * sizeof(T)).wait();
    return p;
}
template<class T> static std::vector<T> host(sycl::queue& q, const T* p, size_t n) {
    std::vector<T> h(n); q.memcpy(h.data(), p, n * sizeof(T)).wait(); return h;
}

static const char* dn(int dt) { return dt == 13 ? "Q5_K" : "Q8_0"; }

// ---------------------------------------------------------------------------
// 1. One-hot exactness: ncols one-hot inputs pick w[r][k] for every (r, k).
// Q8_0: d*q is exact in f32 -> bit-exact both kernels. Q5_K: decode within one
// f32 rounding of (d1*q - m1); prefill bf16 within one bf16 ulp of bf16(w).
static void test_exact(sycl::queue& q, std::mt19937& rng, int dtype) {
    const int nrows = 64, ncols = dtype == 13 ? 256 : 64;
    Experts E = make_random(rng, dtype, 1, nrows, ncols);
    if (dtype == 8)  // every int8 value at every position
        for (int r = 0; r < nrows; r++) for (int k = 0; k < ncols; k++)
            E.w[r * E.row_bytes() + (k / 32) * 34 + 2 + k % 32] = (uint8_t)((4 * r + k) & 255);
    std::vector<float> ref((size_t)nrows * ncols);
    for (int r = 0; r < nrows; r++) E.deq_row(0, r, &ref[(size_t)r * ncols]);

    std::vector<float> x((size_t)ncols * ncols, 0.0f);
    for (int k = 0; k < ncols; k++) x[(size_t)k * ncols + k] = 1.0f;
    std::vector<int> ids(ncols, 0);
    uint8_t* dw = dev(q, E.w); int* di = dev(q, ids); float* dx = dev(q, x);
    float* dout = sycl::malloc_device<float>((size_t)ncols * nrows, q);
    int rc = laiath_esimd_moe_q5k_q80_matvec_byid(dw, di, E.stride, 1, nullptr, dx, 1, dout, nrows, ncols, ncols, dtype);
    q.wait();
    CHECK(rc == 0, "%s exact decode rc=%d", dn(dtype), rc);
    auto o = host(q, dout, (size_t)ncols * nrows);
    int bad = 0, inexact = 0;
    for (int k = 0; k < ncols; k++) for (int r = 0; r < nrows; r++) {
        const float g = o[(size_t)k * nrows + r], want = ref[(size_t)r * ncols + k];
        if (g == want) continue;
        inexact++;
        bool ok = false;
        if (dtype == 13) {
            float d1, m1; int qv; q5k_elem(E.row(0, r), k, d1, m1, qv);
            ok = std::fabs(g - want) <= std::ldexp(std::fabs(d1 * qv) + std::fabs(m1), -23);
        }
        if (!ok && bad++ < 5) std::printf("  decode exact k=%d r=%d got %.9g want %.9g\n", k, r, g, want);
    }
    CHECK(bad == 0, "%s exact decode mismatches=%d", dn(dtype), bad);

    std::vector<uint16_t> xb((size_t)ncols * ncols, 0);
    for (int k = 0; k < ncols; k++) xb[(size_t)k * ncols + k] = f2bf(1.0f);
    std::vector<int> ch = {0, 0, ncols};
    uint16_t* dxb = dev(q, xb); int* dch = dev(q, ch);
    uint16_t* dob = sycl::malloc_device<uint16_t>((size_t)ncols * nrows, q);
    rc = laiath_esimd_moe_q5k_q80_chunked_bf16io(dch, 1, dw, E.stride, 1, nullptr, dxb, dob, nrows, ncols, dtype);
    q.wait();
    CHECK(rc == 0, "%s exact prefill rc=%d", dn(dtype), rc);
    auto ob = host(q, dob, (size_t)ncols * nrows);
    int pbad = 0, pinexact = 0;
    for (int k = 0; k < ncols; k++) for (int r = 0; r < nrows; r++) {
        const uint16_t g = ob[(size_t)k * nrows + r], want = f2bf(ref[(size_t)r * ncols + k]);
        if (g == want) continue;
        pinexact++;
        const bool ok = (dtype == 13) && (std::abs((int)g - (int)want) <= 1) && ((g ^ want) & 0x8000) == 0;
        if (!ok && pbad++ < 5) std::printf("  prefill exact k=%d r=%d got %g want %g\n", k, r, bf2f(g), bf2f(want));
    }
    CHECK(pbad == 0, "%s exact prefill mismatches=%d", dn(dtype), pbad);
    std::printf("[exact %s] %d rows x %d cols: decode bad=%d (inexact-within-1-rounding %d), prefill bad=%d (1-ulp %d)\n",
                dn(dtype), nrows, ncols, bad, inexact, pbad, pinexact);
    sycl::free(dw, q); sycl::free(di, q); sycl::free(dx, q); sycl::free(dout, q);
    sycl::free(dxb, q); sycl::free(dch, q); sycl::free(dob, q);
}

// ---------------------------------------------------------------------------
// 2. Decode random shapes: gate_up (in_div = top_k) and down (in_div = 1)
static void test_decode(sycl::queue& q, std::mt19937& rng, const char* name, int dtype,
                        int nrows, int ncols, int in_div) {
    const int ne = 16, n_tok = 3, top_k = 8, n_pairs = n_tok * top_k;
    Experts E = make_random(rng, dtype, ne, nrows, ncols);
    const int n_in = (in_div == 1) ? n_pairs : n_tok;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)n_in * ncols); for (auto& v : x) v = nd(rng);
    std::vector<int> ids(n_pairs);
    std::uniform_int_distribution<int> eid(0, ne - 1);
    for (auto& v : ids) v = eid(rng);
    ids[3] = -1; ids[11] = ne;  // bad ids -> zero rows
    std::vector<float> scale(ne); std::uniform_real_distribution<float> us(0.25f, 3.f);
    for (auto& s : scale) s = us(rng);

    uint8_t* dw = dev(q, E.w); int* di = dev(q, ids); float* dx = dev(q, x); float* ds = dev(q, scale);
    const size_t on = (size_t)n_pairs * nrows;
    float* d0 = sycl::malloc_device<float>(on, q);
    float* d1 = sycl::malloc_device<float>(on, q);
    q.fill(d0, std::nanf(""), on).wait(); q.fill(d1, std::nanf(""), on).wait();
    int rc0 = laiath_esimd_moe_q5k_q80_matvec_byid(dw, di, E.stride, ne, nullptr, dx, in_div, d0, nrows, ncols, n_pairs, dtype);
    int rc1 = laiath_esimd_moe_q5k_q80_matvec_byid(dw, di, E.stride, ne, ds, dx, in_div, d1, nrows, ncols, n_pairs, dtype);
    q.wait();
    CHECK(rc0 == 0 && rc1 == 0, "%s decode rc %d %d", name, rc0, rc1);
    auto o0 = host(q, d0, on), o1 = host(q, d1, on);

    std::vector<float> wr(ncols);
    std::vector<double> got, want; int zero_bad = 0, scale_bad = 0;
    for (int p = 0; p < n_pairs; p++) {
        const int e = ids[p];
        for (int r = 0; r < nrows; r++) {
            float g0 = o0[(size_t)p * nrows + r], g1 = o1[(size_t)p * nrows + r];
            if (e < 0 || e >= ne) { if (fbits(g0) != 0 || fbits(g1) != 0) zero_bad++; continue; }
            E.deq_row(e, r, wr.data());
            const float* xi = &x[(size_t)(p / in_div) * ncols];
            double acc = 0; for (int k = 0; k < ncols; k++) acc += (double)wr[k] * xi[k];
            got.push_back(g1); want.push_back(acc * scale[e]);
            if (fbits(g1) != fbits(g0 * scale[e])) scale_bad++;
        }
    }
    double c = cosine(got, want);
    CHECK(c >= 0.9999, "%s decode cos=%.8f", name, c);
    CHECK(zero_bad == 0, "%s decode bad-id rows not zero: %d", name, zero_bad);
    CHECK(scale_bad == 0, "%s decode scaled != fl(null*s): %d", name, scale_bad);

    // C-ORDER: move expert ids[0] to another slot (copy bytes + scale) -> bit-identical
    {
        const int e = ids[0], j = (e + 5) % ne;
        Experts E2 = E;
        std::memcpy(E2.w.data() + j * E.stride, E.w.data() + e * E.stride, E.stride);
        std::vector<float> s2 = scale; s2[j] = scale[e];
        std::vector<int> ids2 = ids; for (auto& v : ids2) if (v == e) v = j; else if (v == j) v = -1;
        uint8_t* dw2 = dev(q, E2.w); int* di2 = dev(q, ids2); float* ds2 = dev(q, s2);
        float* d2 = sycl::malloc_device<float>(on, q);
        laiath_esimd_moe_q5k_q80_matvec_byid(dw2, di2, E.stride, ne, ds2, dx, in_div, d2, nrows, ncols, n_pairs, dtype);
        q.wait();
        auto o2 = host(q, d2, on); int diff = 0;
        for (int p = 0; p < n_pairs; p++) if (ids[p] == e)
            for (int r = 0; r < nrows; r++) if (fbits(o2[(size_t)p * nrows + r]) != fbits(o1[(size_t)p * nrows + r])) diff++;
        CHECK(diff == 0, "%s decode slot-move not bit-identical: %d", name, diff);
        sycl::free(dw2, q); sycl::free(di2, q); sycl::free(ds2, q); sycl::free(d2, q);
    }
    int r2r = 0;
    for (int it = 0; it < 4; it++) {
        laiath_esimd_moe_q5k_q80_matvec_byid(dw, di, E.stride, ne, ds, dx, in_div, d1, nrows, ncols, n_pairs, dtype);
        q.wait();
        auto o = host(q, d1, on);
        if (std::memcmp(o.data(), o1.data(), on * 4) != 0) r2r++;
    }
    CHECK(r2r == 0, "%s decode R2R diverged in %d/4 runs", name, r2r);
    std::printf("[decode %s %s] nrows=%d ncols=%d in_div=%d cos=%.9f zero_bad=%d scale_bad=%d r2r_diff=%d\n",
                name, dn(dtype), nrows, ncols, in_div, c, zero_bad, scale_bad, r2r);
    sycl::free(dw, q); sycl::free(di, q); sycl::free(dx, q); sycl::free(ds, q);
    sycl::free(d0, q); sycl::free(d1, q);
}

// ---------------------------------------------------------------------------
// 3. Prefill chunked GEMM: tails nt in {1,15,16,17,37}, bad eid, nt=0 chunk
static std::vector<uint16_t> run_chunked(sycl::queue& q, int dtype, const std::vector<int>& ch, const uint8_t* dw,
                                         long long stride, int ne, const float* ds, const uint16_t* dx,
                                         int total, int nrows, int ncols, int* rc_out) {
    int* dch = dev(q, ch);
    uint16_t* dout = sycl::malloc_device<uint16_t>((size_t)total * nrows, q);
    q.fill(dout, (uint16_t)0x7fc1, (size_t)total * nrows).wait();
    *rc_out = laiath_esimd_moe_q5k_q80_chunked_bf16io(dch, (int)ch.size() / 3, dw, stride, ne, ds, dx, dout, nrows, ncols, dtype);
    q.wait();
    auto o = host(q, dout, (size_t)total * nrows);
    sycl::free(dch, q); sycl::free(dout, q);
    return o;
}

static void test_prefill(sycl::queue& q, std::mt19937& rng, const char* name, int dtype, int nrows, int ncols) {
    const int ne = 16;
    Experts E = make_random(rng, dtype, ne, nrows, ncols);
    const int nts[] = {1, 15, 16, 17, 37, 5};
    const int eids[] = {2, 7, 0, 15, 9, -1};
    std::vector<int> ch; int t = 0;
    for (int i = 0; i < 6; i++) { ch.push_back(eids[i]); ch.push_back(t); ch.push_back(nts[i]); t += nts[i]; }
    ch.push_back(3); ch.push_back(t); ch.push_back(0);
    const int total = t;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> xb((size_t)total * ncols); for (auto& v : xb) v = f2bf(nd(rng));
    std::vector<float> scale(ne); std::uniform_real_distribution<float> us(0.25f, 3.f);
    for (auto& s : scale) s = us(rng);
    std::vector<float> scale_p2(ne); for (int e = 0; e < ne; e++) scale_p2[e] = (e & 1) ? 2.0f : 0.5f;

    uint8_t* dw = dev(q, E.w); uint16_t* dx = dev(q, xb);
    float* ds = dev(q, scale); float* dp2 = dev(q, scale_p2);
    int rc0, rc1, rc2;
    auto o0 = run_chunked(q, dtype, ch, dw, E.stride, ne, nullptr, dx, total, nrows, ncols, &rc0);
    auto o1 = run_chunked(q, dtype, ch, dw, E.stride, ne, ds, dx, total, nrows, ncols, &rc1);
    auto o2 = run_chunked(q, dtype, ch, dw, E.stride, ne, dp2, dx, total, nrows, ncols, &rc2);
    CHECK(rc0 == 0 && rc1 == 0 && rc2 == 0, "%s prefill rc %d %d %d", name, rc0, rc1, rc2);

    std::vector<float> wr(ncols);
    std::vector<double> got, want; int zero_bad = 0, p2_bad = 0, untouched = 0;
    for (int c = 0; c < 6; c++) {
        const int e = ch[c * 3], t0 = ch[c * 3 + 1], nt = ch[c * 3 + 2];
        for (int m = 0; m < nt; m++) for (int r = 0; r < nrows; r++) {
            const size_t oi = (size_t)(t0 + m) * nrows + r;
            if (o1[oi] == 0x7fc1) untouched++;
            if (e < 0) { if (o0[oi] != 0 || o1[oi] != 0) zero_bad++; continue; }
            E.deq_row(e, r, wr.data());
            double acc = 0; for (int k = 0; k < ncols; k++) acc += (double)wr[k] * bf2f(xb[(size_t)(t0 + m) * ncols + k]);
            got.push_back(bf2f(o1[oi])); want.push_back(acc * scale[e]);
            if (bf2f(o2[oi]) != bf2f(o0[oi]) * scale_p2[e]) p2_bad++;
        }
    }
    double cs = cosine(got, want);
    CHECK(cs >= 0.9999, "%s prefill cos=%.8f", name, cs);
    CHECK(zero_bad == 0, "%s prefill bad-id rows not zero: %d", name, zero_bad);
    CHECK(p2_bad == 0, "%s prefill pow2 scale != null*s: %d", name, p2_bad);
    CHECK(untouched == 0, "%s prefill rows not written: %d", name, untouched);

    {   // C-ORDER (a): re-chunk 37 -> 20 + 17 and 17 -> 1 + 16
        std::vector<int> ch2;
        for (int c = 0; c < 6; c++) {
            const int e = ch[c * 3], t0 = ch[c * 3 + 1], nt = ch[c * 3 + 2];
            if (nt == 37) { int a[] = {e, t0, 20, e, t0 + 20, 17}; ch2.insert(ch2.end(), a, a + 6); }
            else if (nt == 17) { int a[] = {e, t0, 1, e, t0 + 1, 16}; ch2.insert(ch2.end(), a, a + 6); }
            else { int a[] = {e, t0, nt}; ch2.insert(ch2.end(), a, a + 3); }
        }
        int rc; auto o3 = run_chunked(q, dtype, ch2, dw, E.stride, ne, ds, dx, total, nrows, ncols, &rc);
        CHECK(rc == 0 && std::memcmp(o3.data(), o1.data(), o1.size() * 2) == 0, "%s prefill re-chunk not bit-identical", name);
    }
    {   // C-ORDER (b): move expert 9 into slot 4
        Experts E2 = E;
        std::memcpy(E2.w.data() + 4 * E.stride, E.w.data() + 9 * E.stride, E.stride);
        std::vector<float> s2 = scale; s2[4] = scale[9];
        std::vector<int> ch2 = ch; for (size_t c = 0; c < ch2.size(); c += 3) if (ch2[c] == 9) ch2[c] = 4;
        uint8_t* dw2 = dev(q, E2.w); float* ds2 = dev(q, s2);
        int rc; auto o3 = run_chunked(q, dtype, ch2, dw2, E.stride, ne, ds2, dx, total, nrows, ncols, &rc);
        CHECK(rc == 0 && std::memcmp(o3.data(), o1.data(), o1.size() * 2) == 0, "%s prefill slot-move not bit-identical", name);
        sycl::free(dw2, q); sycl::free(ds2, q);
    }
    {   // R2R: 4 runs into one buffer, no re-zero
        int* dch = dev(q, ch);
        uint16_t* dout = sycl::malloc_device<uint16_t>((size_t)total * nrows, q);
        int r2r = 0;
        for (int it = 0; it < 4; it++) {
            laiath_esimd_moe_q5k_q80_chunked_bf16io(dch, (int)ch.size() / 3, dw, E.stride, ne, ds, dx, dout, nrows, ncols, dtype);
            q.wait();
            auto o = host(q, dout, (size_t)total * nrows);
            if (std::memcmp(o.data(), o1.data(), o1.size() * 2) != 0) r2r++;
        }
        CHECK(r2r == 0, "%s prefill R2R diverged in %d/4", name, r2r);
        std::printf("[prefill %s %s] nrows=%d ncols=%d rows=%d cos=%.9f zero_bad=%d pow2_bad=%d r2r_diff=%d\n",
                    name, dn(dtype), nrows, ncols, total, cs, zero_bad, p2_bad, r2r);
        sycl::free(dch, q); sycl::free(dout, q);
    }
    sycl::free(dw, q); sycl::free(dx, q); sycl::free(ds, q); sycl::free(dp2, q);
}

// 4. -4 contract (no kernel launched)
static void test_contract(sycl::queue& q) {
    uint8_t* dw = sycl::malloc_device<uint8_t>(4096, q);
    const long long s5 = 2304LL * 9 * 176;
    int r[10];
    r[0] = laiath_esimd_moe_q5k_q80_matvec_byid(dw, nullptr, s5, 8, nullptr, nullptr, 1, nullptr, 2304, 1152, 1, 13); // Q5_K ncols%256
    r[1] = laiath_esimd_moe_q5k_q80_chunked_bf16io(nullptr, 1, dw, s5, 8, nullptr, nullptr, nullptr, 2304, 1152, 13);
    r[2] = laiath_esimd_moe_q5k_q80_matvec_byid(dw, nullptr, s5, 8, nullptr, nullptr, 1, nullptr, 2304, 1120, 1, 8);  // Q8_0 ncols%64
    r[3] = laiath_esimd_moe_q5k_q80_matvec_byid(dw, nullptr, s5, 8, nullptr, nullptr, 1, nullptr, 2304, 2304, 1, 12); // dtype
    r[4] = laiath_esimd_moe_q5k_q80_chunked_bf16io(nullptr, 1, dw, s5, 8, nullptr, nullptr, nullptr, 2304, 2304, 40);
    r[5] = laiath_esimd_moe_q5k_q80_matvec_byid(dw, nullptr, s5, 8, nullptr, nullptr, 0, nullptr, 2304, 2304, 1, 13); // in_div
    r[6] = laiath_esimd_moe_q5k_q80_chunked_bf16io(nullptr, 1, dw, s5, 8, nullptr, nullptr, nullptr, 12, 2304, 13);   // nrows%8
    r[7] = laiath_esimd_moe_q5k_q80_matvec_byid(dw + 2, nullptr, s5, 8, nullptr, nullptr, 1, nullptr, 2304, 2304, 1, 13); // base%4
    r[8] = laiath_esimd_moe_q5k_q80_chunked_bf16io(nullptr, 1, dw, s5 + 2, 8, nullptr, nullptr, nullptr, 2304, 2304, 13); // stride%4
    r[9] = laiath_esimd_moe_q5k_q80_matvec_byid(dw, nullptr, s5, 8, nullptr, nullptr, 1, nullptr, 2304, 2304, 0, 13);  // nothing to do
    int bad = 0; for (int i = 0; i < 9; i++) if (r[i] != -4) { bad++; std::printf("  contract case %d rc=%d\n", i, r[i]); }
    CHECK(bad == 0 && r[9] == 0, "contract -4 (bad=%d, empty rc=%d)", bad, r[9]);
    std::printf("[contract] -4 cases bad=%d, n_pairs=0 rc=%d\n", bad, r[9]);
    sycl::free(dw, q);
}

// ---------------------------------------------------------------------------
// 5. Microbench (128 experts; decode = 1 token top-8, prefill = 4096 routed rows)
template<int DT, int R>
static double bench_decode(sycl::queue& q, const uint8_t* dw, long long stride, const int* di_all, int n_sets,
                           const float* ds, const float* dx, int in_div, float* dout, int nrows, int ncols) {
    const int iters = 200;
    for (int i = 0; i < 10; i++)
        submit_q58_matvec_byid<DT, R>(q, dw, di_all + (i % n_sets) * 8, stride, 128, ds, dx, in_div, dout, nrows, ncols, 8);
    q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++)
        submit_q58_matvec_byid<DT, R>(q, dw, di_all + (i % n_sets) * 8, stride, 128, ds, dx, in_div, dout, nrows, ncols, 8);
    q.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

template<int DT>
static void bench_one(sycl::queue& q, std::mt19937& rng, const char* n, int nrows, int ncols, int in_div) {
    Experts E = make_random(rng, DT, 128, nrows, ncols);
    const int n_sets = 64;
    std::vector<int> ids(n_sets * 8);
    for (int i = 0; i < n_sets; i++) for (int k = 0; k < 8; k++) ids[i * 8 + k] = (i * 8 + k * 16 + i) % 128;
    std::vector<float> x(8 * ncols, 0.5f), sc(128, 1.0f);
    uint8_t* dw = dev(q, E.w); int* di = dev(q, ids); float* dx = dev(q, x); float* ds = dev(q, sc);
    float* dout = sycl::malloc_device<float>((size_t)8 * nrows, q);
    const double mb = 8.0 * E.stride / 1e6;
    double t1 = bench_decode<DT, 1>(q, dw, E.stride, di, n_sets, ds, dx, in_div, dout, nrows, ncols);
    double t2 = bench_decode<DT, 2>(q, dw, E.stride, di, n_sets, ds, dx, in_div, dout, nrows, ncols);
    double t4 = bench_decode<DT, 4>(q, dw, E.stride, di, n_sets, ds, dx, in_div, dout, nrows, ncols);
    double t8 = bench_decode<DT, 8>(q, dw, E.stride, di, n_sets, ds, dx, in_div, dout, nrows, ncols);
    std::printf("[bench decode %s %s] 8 experts %.1f MB: R1 %.1f us (%.1f GB/s) R2 %.1f us (%.1f GB/s) R4 %.1f us (%.1f GB/s) R8 %.1f us (%.1f GB/s)\n",
                n, dn(DT), mb, t1, mb / t1 * 1e3, t2, mb / t2 * 1e3, t4, mb / t4 * 1e3, t8, mb / t8 * 1e3);
    const int total = 4096;
    std::vector<int> ch; for (int e = 0; e < 128; e++) { ch.push_back(e); ch.push_back(e * 32); ch.push_back(32); }
    std::vector<uint16_t> xb((size_t)total * ncols, f2bf(0.25f));
    int* dch = dev(q, ch); uint16_t* dxb = dev(q, xb);
    uint16_t* dob = sycl::malloc_device<uint16_t>((size_t)total * nrows, q);
    for (int i = 0; i < 3; i++) laiath_esimd_moe_q5k_q80_chunked_bf16io(dch, 128, dw, E.stride, 128, ds, dxb, dob, nrows, ncols, DT);
    q.wait();
    const int it = 10;
    auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < it; i++) laiath_esimd_moe_q5k_q80_chunked_bf16io(dch, 128, dw, E.stride, 128, ds, dxb, dob, nrows, ncols, DT);
    q.wait();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / it;
    double tflops = 2.0 * total * nrows * ncols / (us * 1e-6) / 1e12;
    std::printf("[bench prefill %s %s] 4096 rows / 128 experts: %.1f us, %.2f TFLOP/s, weights %.1f MB -> %.1f GB/s\n",
                n, dn(DT), us, tflops, 128.0 * E.stride / 1e6, 128.0 * E.stride / 1e3 / us);
    sycl::free(dw, q); sycl::free(di, q); sycl::free(dx, q); sycl::free(ds, q); sycl::free(dout, q);
    sycl::free(dch, q); sycl::free(dxb, q); sycl::free(dob, q);
}

} // namespace ult

int main(int argc, char** argv) {
    using namespace ult;
    auto& q = get_queue();
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(20261209);
    test_exact(q, rng, 13);
    test_exact(q, rng, 8);
    test_decode(q, rng, "gate_up", 13, 2304, 2304, 8);   // layers 20-23 ffn_gate_up_exps
    test_decode(q, rng, "down", 8, 2304, 1152, 1);       // layers 20-23 ffn_down_exps
    test_decode(q, rng, "q80_2304", 8, 2304, 2304, 8);
    test_decode(q, rng, "odd_rows", 13, 30, 256, 1);     // R = 2 path
    test_decode(q, rng, "R1_rows", 8, 7, 64, 1);         // R = 1 path
    test_prefill(q, rng, "gate_up", 13, 2304, 2304);
    test_prefill(q, rng, "down", 8, 2304, 1152);
    test_contract(q);
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_one<13>(q, rng, "gate_up", 2304, 2304, 8);
        bench_one<8>(q, rng, "down", 2304, 1152, 1);
    }
    std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
