// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// KD1 standalone ULT + microbench for the NVFP4 (ggml type 40) MoE expert
// kernels in sycl/esimd_moe_batched.cpp:
//   laiath_esimd_moe_fp4_matvec_byid   (decode, M = 1 per pair, f32 I/O)
//   laiath_esimd_moe_fp4_chunked_bf16io (prefill grouped GEMM, DPAS, bf16 I/O)
//
// Build (Linux, oneAPI sourced; from laiath/crates/laiath-kernels):
//   JIT: icpx -fsycl -O2 -std=c++17 -I sycl tests/sycl_ult/nvfp4_moe_ult.cpp -o nvfp4_moe_ult
//   AOT: icpx -fsycl -O2 -std=c++17 -I sycl -fsycl-targets=spir64_gen \
//          -Xs "-device ptl -options -doubleGRF" tests/sycl_ult/nvfp4_moe_ult.cpp -o nvfp4_moe_ult_aot
//   negative control (must FAIL to compile on the static_assert):
//        icpx -fsycl -fsyntax-only -std=c++17 -I sycl -DLAIATH_FP4_NEGATIVE_CONTROL tests/sycl_ult/nvfp4_moe_ult.cpp
// Run: ./nvfp4_moe_ult [--bench]     exit 0 = all checks PASS
//
// Checks: exhaustive bit-exact dequant (every scale byte x every nibble, both
// kernels), random gate_up/down shapes vs an f64 oracle (cos >= 0.9999), bad
// ids -> 0, scale == fl(null * s), prefill tails nt in {1,15,16,17,37},
// C-ORDER (re-chunking and moving an expert to another slot are bit-identical),
// run-to-run 4x bit-identical without re-zeroing the output.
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

static float ue4m3(uint8_t s) {
    if (s == 0 || s == 0x7F) return 0.0f;
    int ex = (s >> 3) & 0xF; float man = (float)(s & 7);
    if (ex == 0) return man * std::ldexp(1.0f, -9);
    return (1.0f + man / 8.0f) * std::ldexp(1.0f, ex - 7);
}
static float nib(uint8_t n) {
    static const float E[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    float v = E[n & 7]; return (n & 8) ? -v : v;
}
// dequant one row of `ncols` from NVFP4 bytes
static void deq_row(const uint8_t* src, int ncols, float* out) {
    for (int b = 0; b < ncols / 64; b++) {
        const uint8_t* p = src + b * 36;
        for (int g = 0; g < 4; g++) {
            float s = ue4m3(p[g]);
            for (int j = 0; j < 8; j++) {
                uint8_t by = p[4 + 8 * g + j];
                out[b * 64 + 16 * g + j] = nib(by & 0xF) * s;
                out[b * 64 + 16 * g + 8 + j] = nib(by >> 4) * s;
            }
        }
    }
}
static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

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

struct Experts {
    int n_experts, nrows, ncols; long long stride; std::vector<uint8_t> w;
    long long row_bytes() const { return (long long)ncols / 64 * 36; }
    const uint8_t* row(int e, int r) const { return w.data() + e * stride + r * row_bytes(); }
};
static Experts make_random(std::mt19937& rng, int ne, int nrows, int ncols) {
    Experts E{ne, nrows, ncols, 0, {}};
    E.stride = (long long)nrows * E.row_bytes();
    E.w.resize((size_t)ne * E.stride);
    std::uniform_int_distribution<int> byte(0, 255), sc(0x28, 0x48);
    for (int e = 0; e < ne; e++) for (int r = 0; r < nrows; r++) {
        uint8_t* p = E.w.data() + e * E.stride + r * E.row_bytes();
        for (int b = 0; b < ncols / 64; b++) {
            for (int g = 0; g < 4; g++) p[b * 36 + g] = (uint8_t)sc(rng);
            for (int j = 4; j < 36; j++) p[b * 36 + j] = (uint8_t)byte(rng);
        }
    }
    return E;
}

// ---------------------------------------------------------------------------
// 1. Exhaustive bit-exact dequant: 256 rows (row r has group scale bytes
// (r + 64g) & 255, i.e. every byte value in every group position), 1 block,
// nibble of element k in row r = (k + r) & 15. One-hot inputs pick w[r][k].
static void test_exact(sycl::queue& q) {
    const int nrows = 256, ncols = 64;
    Experts E{1, nrows, ncols, 0, {}};
    E.stride = (long long)nrows * E.row_bytes(); E.w.assign(E.stride, 0);
    for (int r = 0; r < nrows; r++) {
        uint8_t* p = E.w.data() + r * 36;
        for (int g = 0; g < 4; g++) p[g] = (uint8_t)((r + 64 * g) & 255);
        for (int g = 0; g < 4; g++) for (int j = 0; j < 8; j++) {
            int klo = 16 * g + j, khi = 16 * g + 8 + j;
            p[4 + 8 * g + j] = (uint8_t)(((klo + r) & 15) | (((khi + r) & 15) << 4));
        }
    }
    std::vector<float> ref((size_t)nrows * ncols);
    for (int r = 0; r < nrows; r++) deq_row(E.row(0, r), ncols, &ref[(size_t)r * ncols]);
    // oracle self-check against the documented formula on a few bytes
    CHECK(ue4m3(0xFF) == 480.0f && ue4m3(0x7E) == 448.0f && ue4m3(0x80) == 0.0f, "oracle ue4m3");

    // decode: n_pairs = 64 one-hot inputs
    std::vector<float> x((size_t)ncols * ncols, 0.0f);
    for (int k = 0; k < ncols; k++) x[(size_t)k * ncols + k] = 1.0f;
    std::vector<int> ids(ncols, 0);
    uint8_t* dw = dev(q, E.w); int* di = dev(q, ids); float* dx = dev(q, x);
    float* dout = sycl::malloc_device<float>((size_t)ncols * nrows, q);
    int rc = laiath_esimd_moe_fp4_matvec_byid(dw, di, E.stride, 1, nullptr, dx, 1, dout, nrows, ncols, ncols, 40);
    q.wait();
    CHECK(rc == 0, "exact decode rc=%d", rc);
    auto o = host(q, dout, (size_t)ncols * nrows);
    int bad = 0;
    for (int k = 0; k < ncols; k++) for (int r = 0; r < nrows; r++)
        if (o[(size_t)k * nrows + r] != ref[(size_t)r * ncols + k]) {
            if (bad++ < 5) std::printf("  decode exact k=%d r=%d got %g want %g\n", k, r, o[(size_t)k * nrows + r], ref[(size_t)r * ncols + k]);
        }
    CHECK(bad == 0, "exact decode mismatches=%d", bad);

    // prefill: 64 token rows one-hot bf16, one chunk
    std::vector<uint16_t> xb((size_t)ncols * ncols, 0);
    for (int k = 0; k < ncols; k++) xb[(size_t)k * ncols + k] = f2bf(1.0f);
    std::vector<int> ch = {0, 0, ncols};
    uint16_t* dxb = dev(q, xb); int* dch = dev(q, ch);
    uint16_t* dob = sycl::malloc_device<uint16_t>((size_t)ncols * nrows, q);
    rc = laiath_esimd_moe_fp4_chunked_bf16io(dch, 1, dw, E.stride, 1, nullptr, dxb, dob, nrows, ncols, 40);
    q.wait();
    CHECK(rc == 0, "exact prefill rc=%d", rc);
    auto ob = host(q, dob, (size_t)ncols * nrows);
    bad = 0;
    for (int k = 0; k < ncols; k++) for (int r = 0; r < nrows; r++) {
        float want = ref[(size_t)r * ncols + k];
        float got = bf2f(ob[(size_t)k * nrows + r]);
        if (got != want) { if (bad++ < 5) std::printf("  prefill exact k=%d r=%d got %g want %g\n", k, r, got, want); }
    }
    CHECK(bad == 0, "exact prefill mismatches=%d", bad);
    std::printf("[exact] decode+prefill 256 scale bytes x 16 nibbles: %s\n", bad == 0 ? "ok" : "FAIL");
    sycl::free(dw, q); sycl::free(di, q); sycl::free(dx, q); sycl::free(dout, q);
    sycl::free(dxb, q); sycl::free(dch, q); sycl::free(dob, q);
}

// ---------------------------------------------------------------------------
// 2. Decode random shapes: gate_up (in_div = top_k) and down (in_div = 1)
static void test_decode(sycl::queue& q, std::mt19937& rng, const char* name,
                        int nrows, int ncols, int in_div) {
    const int ne = 16, n_tok = 3, top_k = 8, n_pairs = n_tok * top_k;
    Experts E = make_random(rng, ne, nrows, ncols);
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
    int rc0 = laiath_esimd_moe_fp4_matvec_byid(dw, di, E.stride, ne, nullptr, dx, in_div, d0, nrows, ncols, n_pairs, 40);
    int rc1 = laiath_esimd_moe_fp4_matvec_byid(dw, di, E.stride, ne, ds, dx, in_div, d1, nrows, ncols, n_pairs, 40);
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
            deq_row(E.row(e, r), ncols, wr.data());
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
        laiath_esimd_moe_fp4_matvec_byid(dw2, di2, E.stride, ne, ds2, dx, in_div, d2, nrows, ncols, n_pairs, 40);
        q.wait();
        auto o2 = host(q, d2, on); int diff = 0;
        for (int p = 0; p < n_pairs; p++) if (ids[p] == e)
            for (int r = 0; r < nrows; r++) if (fbits(o2[(size_t)p * nrows + r]) != fbits(o1[(size_t)p * nrows + r])) diff++;
        CHECK(diff == 0, "%s decode slot-move not bit-identical: %d", name, diff);
        sycl::free(dw2, q); sycl::free(di2, q); sycl::free(ds2, q); sycl::free(d2, q);
    }
    // R2R: 4 more runs into the same buffer, no re-zero -> bit-identical
    int r2r = 0;
    for (int it = 0; it < 4; it++) {
        laiath_esimd_moe_fp4_matvec_byid(dw, di, E.stride, ne, ds, dx, in_div, d1, nrows, ncols, n_pairs, 40);
        q.wait();
        auto o = host(q, d1, on);
        if (std::memcmp(o.data(), o1.data(), on * 4) != 0) r2r++;
    }
    CHECK(r2r == 0, "%s decode R2R diverged in %d/4 runs", name, r2r);
    std::printf("[decode %s] nrows=%d ncols=%d in_div=%d cos=%.9f zero_bad=%d scale_bad=%d r2r_diff=%d\n",
                name, nrows, ncols, in_div, c, zero_bad, scale_bad, r2r);
    sycl::free(dw, q); sycl::free(di, q); sycl::free(dx, q); sycl::free(ds, q);
    sycl::free(d0, q); sycl::free(d1, q);
}

// ---------------------------------------------------------------------------
// 3. Prefill chunked GEMM: tails nt in {1,15,16,17,37}, bad eid, nt=0 chunk
static std::vector<uint16_t> run_chunked(sycl::queue& q, const std::vector<int>& ch, const uint8_t* dw,
                                         long long stride, int ne, const float* ds, const uint16_t* dx,
                                         int total, int nrows, int ncols, int* rc_out) {
    int* dch = dev(q, ch);
    uint16_t* dout = sycl::malloc_device<uint16_t>((size_t)total * nrows, q);
    q.fill(dout, (uint16_t)0x7fc1, (size_t)total * nrows).wait();
    *rc_out = laiath_esimd_moe_fp4_chunked_bf16io(dch, (int)ch.size() / 3, dw, stride, ne, ds, dx, dout, nrows, ncols, 40);
    q.wait();
    auto o = host(q, dout, (size_t)total * nrows);
    sycl::free(dch, q); sycl::free(dout, q);
    return o;
}

static void test_prefill(sycl::queue& q, std::mt19937& rng, const char* name, int nrows, int ncols) {
    const int ne = 16;
    Experts E = make_random(rng, ne, nrows, ncols);
    const int nts[] = {1, 15, 16, 17, 37, 5};
    const int eids[] = {2, 7, 0, 15, 9, -1};   // last chunk bad id -> zeros
    std::vector<int> ch; int t = 0;
    for (int i = 0; i < 6; i++) { ch.push_back(eids[i]); ch.push_back(t); ch.push_back(nts[i]); t += nts[i]; }
    ch.push_back(3); ch.push_back(t); ch.push_back(0);   // nt = 0 chunk: nothing written
    const int total = t;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> xb((size_t)total * ncols); for (auto& v : xb) v = f2bf(nd(rng));
    std::vector<float> scale(ne); std::uniform_real_distribution<float> us(0.25f, 3.f);
    for (auto& s : scale) s = us(rng);
    std::vector<float> scale_p2(ne); for (int e = 0; e < ne; e++) scale_p2[e] = (e & 1) ? 2.0f : 0.5f;

    uint8_t* dw = dev(q, E.w); uint16_t* dx = dev(q, xb);
    float* ds = dev(q, scale); float* dp2 = dev(q, scale_p2);
    int rc0, rc1, rc2;
    auto o0 = run_chunked(q, ch, dw, E.stride, ne, nullptr, dx, total, nrows, ncols, &rc0);
    auto o1 = run_chunked(q, ch, dw, E.stride, ne, ds, dx, total, nrows, ncols, &rc1);
    auto o2 = run_chunked(q, ch, dw, E.stride, ne, dp2, dx, total, nrows, ncols, &rc2);
    CHECK(rc0 == 0 && rc1 == 0 && rc2 == 0, "%s prefill rc %d %d %d", name, rc0, rc1, rc2);

    std::vector<float> wr(ncols);
    std::vector<double> got, want; int zero_bad = 0, p2_bad = 0;
    for (int c = 0; c < 6; c++) {
        const int e = ch[c * 3], t0 = ch[c * 3 + 1], nt = ch[c * 3 + 2];
        for (int m = 0; m < nt; m++) for (int r = 0; r < nrows; r++) {
            const size_t oi = (size_t)(t0 + m) * nrows + r;
            if (e < 0) { if (o0[oi] != 0 || o1[oi] != 0) zero_bad++; continue; }
            deq_row(E.row(e, r), ncols, wr.data());
            double acc = 0; for (int k = 0; k < ncols; k++) acc += (double)wr[k] * bf2f(xb[(size_t)(t0 + m) * ncols + k]);
            got.push_back(bf2f(o1[oi])); want.push_back(acc * scale[e]);
            // power-of-two scale: bf16(acc*s) == bf16(acc)*s exactly
            if (bf2f(o2[oi]) != bf2f(o0[oi]) * scale_p2[e]) p2_bad++;
        }
    }
    double cs = cosine(got, want);
    CHECK(cs >= 0.9999, "%s prefill cos=%.8f", name, cs);
    CHECK(zero_bad == 0, "%s prefill bad-id rows not zero: %d", name, zero_bad);
    CHECK(p2_bad == 0, "%s prefill pow2 scale != null*s: %d", name, p2_bad);

    // C-ORDER (a): re-chunk the 37-token chunk as 20 + 17 and the 17 as 1 + 16
    // (same rows, same expert) -> bit-identical
    {
        std::vector<int> ch2;
        for (int c = 0; c < 6; c++) {
            const int e = ch[c * 3], t0 = ch[c * 3 + 1], nt = ch[c * 3 + 2];
            if (nt == 37) { int a[] = {e, t0, 20, e, t0 + 20, 17}; ch2.insert(ch2.end(), a, a + 6); }
            else if (nt == 17) { int a[] = {e, t0, 1, e, t0 + 1, 16}; ch2.insert(ch2.end(), a, a + 6); }
            else { int a[] = {e, t0, nt}; ch2.insert(ch2.end(), a, a + 3); }
        }
        int rc; auto o3 = run_chunked(q, ch2, dw, E.stride, ne, ds, dx, total, nrows, ncols, &rc);
        CHECK(rc == 0 && std::memcmp(o3.data(), o1.data(), o1.size() * 2) == 0, "%s prefill re-chunk not bit-identical", name);
    }
    // C-ORDER (b): move expert 9 (37-token chunk) into slot 4 -> bit-identical
    {
        Experts E2 = E;
        std::memcpy(E2.w.data() + 4 * E.stride, E.w.data() + 9 * E.stride, E.stride);
        std::vector<float> s2 = scale; s2[4] = scale[9];
        std::vector<int> ch2 = ch; for (size_t c = 0; c < ch2.size(); c += 3) if (ch2[c] == 9) ch2[c] = 4;
        uint8_t* dw2 = dev(q, E2.w); float* ds2 = dev(q, s2);
        int rc; auto o3 = run_chunked(q, ch2, dw2, E.stride, ne, ds2, dx, total, nrows, ncols, &rc);
        CHECK(rc == 0 && std::memcmp(o3.data(), o1.data(), o1.size() * 2) == 0, "%s prefill slot-move not bit-identical", name);
        sycl::free(dw2, q); sycl::free(ds2, q);
    }
    // R2R: 4 runs into one buffer, no re-zero
    {
        int* dch = dev(q, ch);
        uint16_t* dout = sycl::malloc_device<uint16_t>((size_t)total * nrows, q);
        int r2r = 0;
        for (int it = 0; it < 4; it++) {
            laiath_esimd_moe_fp4_chunked_bf16io(dch, (int)ch.size() / 3, dw, E.stride, ne, ds, dx, dout, nrows, ncols, 40);
            q.wait();
            auto o = host(q, dout, (size_t)total * nrows);
            if (std::memcmp(o.data(), o1.data(), o1.size() * 2) != 0) r2r++;
        }
        CHECK(r2r == 0, "%s prefill R2R diverged in %d/4", name, r2r);
        std::printf("[prefill %s] nrows=%d ncols=%d rows=%d cos=%.9f zero_bad=%d pow2_bad=%d r2r_diff=%d\n",
                    name, nrows, ncols, total, cs, zero_bad, p2_bad, r2r);
        sycl::free(dch, q); sycl::free(dout, q);
    }
    // contract: unsupported shapes return -4
    {
        int r1 = laiath_esimd_moe_fp4_chunked_bf16io(nullptr, 1, dw, E.stride, ne, ds, dx, nullptr, nrows, 100, 40);
        int r2 = laiath_esimd_moe_fp4_chunked_bf16io(nullptr, 1, dw, E.stride, ne, ds, dx, nullptr, 12, ncols, 40);
        int r3 = laiath_esimd_moe_fp4_matvec_byid(dw, nullptr, E.stride, ne, ds, nullptr, 1, nullptr, nrows, ncols, 1, 12);
        CHECK(r1 == -4 && r2 == -4 && r3 == -4, "%s contract -4: %d %d %d", name, r1, r2, r3);
    }
    sycl::free(dw, q); sycl::free(dx, q); sycl::free(ds, q); sycl::free(dp2, q);
}

// ---------------------------------------------------------------------------
// 4. Microbench (128 experts; decode = 1 token top-8, prefill = 512 tokens top-8)
template<int R>
static double bench_decode(sycl::queue& q, const uint8_t* dw, long long stride, const int* di_all, int n_sets,
                           const float* ds, const float* dx, int in_div, float* dout, int nrows, int ncols) {
    const int iters = 200;
    for (int i = 0; i < 10; i++)
        submit_fp4_matvec_byid<40, R>(q, dw, di_all + (i % n_sets) * 8, stride, 128, ds, dx, in_div, dout, nrows, ncols, 8);
    q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++)
        submit_fp4_matvec_byid<40, R>(q, dw, di_all + (i % n_sets) * 8, stride, 128, ds, dx, in_div, dout, nrows, ncols, 8);
    q.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

static void bench(sycl::queue& q, std::mt19937& rng) {
    struct Shp { const char* n; int nrows, ncols, in_div; } shp[] = {{"gate_up", 2304, 2304, 8}, {"down", 2304, 1152, 1}};
    for (auto& s : shp) {
        Experts E = make_random(rng, 128, s.nrows, s.ncols);
        const int n_sets = 64;
        std::vector<int> ids(n_sets * 8);
        for (int i = 0; i < n_sets; i++) for (int k = 0; k < 8; k++) ids[i * 8 + k] = (i * 8 + k * 16 + i) % 128;
        std::vector<float> x(8 * s.ncols, 0.5f), sc(128, 1.0f);
        uint8_t* dw = dev(q, E.w); int* di = dev(q, ids); float* dx = dev(q, x); float* ds = dev(q, sc);
        float* dout = sycl::malloc_device<float>((size_t)8 * s.nrows, q);
        const double mb = 8.0 * E.stride / 1e6;
        double t1 = bench_decode<1>(q, dw, E.stride, di, n_sets, ds, dx, s.in_div, dout, s.nrows, s.ncols);
        double t2 = bench_decode<2>(q, dw, E.stride, di, n_sets, ds, dx, s.in_div, dout, s.nrows, s.ncols);
        double t4 = bench_decode<4>(q, dw, E.stride, di, n_sets, ds, dx, s.in_div, dout, s.nrows, s.ncols);
        double t8 = bench_decode<8>(q, dw, E.stride, di, n_sets, ds, dx, s.in_div, dout, s.nrows, s.ncols);
        std::printf("[bench decode %s] 8 experts %.1f MB: R1 %.1f us (%.1f GB/s) R2 %.1f us (%.1f GB/s) R4 %.1f us (%.1f GB/s) R8 %.1f us (%.1f GB/s)\n",
                    s.n, mb, t1, mb / t1 * 1e3, t2, mb / t2 * 1e3, t4, mb / t4 * 1e3, t8, mb / t8 * 1e3);
        // prefill: 512 tokens x top-8 = 4096 routed rows over 128 experts (32 each)
        const int total = 4096;
        std::vector<int> ch; for (int e = 0; e < 128; e++) { ch.push_back(e); ch.push_back(e * 32); ch.push_back(32); }
        std::vector<uint16_t> xb((size_t)total * s.ncols, f2bf(0.25f));
        int* dch = dev(q, ch); uint16_t* dxb = dev(q, xb);
        uint16_t* dob = sycl::malloc_device<uint16_t>((size_t)total * s.nrows, q);
        for (int i = 0; i < 3; i++) laiath_esimd_moe_fp4_chunked_bf16io(dch, 128, dw, E.stride, 128, ds, dxb, dob, s.nrows, s.ncols, 40);
        q.wait();
        const int it = 10;
        auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < it; i++) laiath_esimd_moe_fp4_chunked_bf16io(dch, 128, dw, E.stride, 128, ds, dxb, dob, s.nrows, s.ncols, 40);
        q.wait();
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / it;
        double tflops = 2.0 * total * s.nrows * s.ncols / (us * 1e-6) / 1e12;
        std::printf("[bench prefill %s] 4096 rows / 128 experts: %.1f us, %.2f TFLOP/s, weights %.1f MB -> %.1f GB/s\n",
                    s.n, us, tflops, 128.0 * E.stride / 1e6, 128.0 * E.stride / 1e3 / us);
        sycl::free(dw, q); sycl::free(di, q); sycl::free(dx, q); sycl::free(ds, q); sycl::free(dout, q);
        sycl::free(dch, q); sycl::free(dxb, q); sycl::free(dob, q);
    }
}

} // namespace ult

int main(int argc, char** argv) {
    using namespace ult;
    auto& q = get_queue();
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(20261209);
    test_exact(q);
    test_decode(q, rng, "gate_up", 2304, 2304, 8);
    test_decode(q, rng, "down", 2304, 1152, 1);
    test_decode(q, rng, "odd_rows", 30, 128, 1);     // R = 2 path
    test_decode(q, rng, "R1_rows", 7, 64, 1);        // R = 1 path
    test_prefill(q, rng, "gate_up", 2304, 2304);
    test_prefill(q, rng, "down", 2304, 1152);
    if (argc > 1 && std::string(argv[1]) == "--bench") bench(q, rng);
    std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
