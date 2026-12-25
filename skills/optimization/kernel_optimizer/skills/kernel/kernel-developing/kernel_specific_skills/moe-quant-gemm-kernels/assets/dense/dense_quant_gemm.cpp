// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dense_quant_gemm.cpp — Dense quantized GEMM reference for Intel BMG.
// ─────────────────────────────────────────────────────────────────────────────
// One matmul C[M,N] = A[M,K] x W[K,N] (+bias, +scale) per format. Uses the same
// convert-then-oneDNN pattern as variant A of the MoE ULT, but with ONE
// weight tensor (no per-expert loop, no grouped-memory API needed).
//
// Supported formats:
//   int4_gs128  W4A16 symmetric INT4, group size 128  — oneDNN u4 native
//   q40_gs32    GGML Q4_0 (GS=32) — needs SIMD repack to oneDNN u4
//   Q4_K        GGML K-quant W4, has min — needs full dequant to fp16
//   Q5_K        GGML K-quant W5 — needs full dequant to fp16
//   Q6_K        GGML K-quant W6 — merge ql+qh, subtract 32 → s8 (EXACT, symmetric)
//   Q8_0        GGML symmetric int8 — oneDNN s8 native
//
// Build:
//   icpx -std=c++20 -fsycl -fsycl-targets=spir64_gen \
//        -Xs "-device bmg -options \"-doubleGRF -cl-intel-256-GRF-per-thread\"" \
//        -O3 -w -I<path-to>/oneDNN/include -L<path-to>/oneDNN/lib \
//        -o dense_quant_gemm.exe dense_quant_gemm.cpp -ldnnl
//
// Run:
//   powershell.exe -Command "& './dense_quant_gemm.exe' <M> <K> <N> <fmt>"
//   e.g.  1024 2048 2048 Q4_K
// ─────────────────────────────────────────────────────────────────────────────

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace esimd_ns = sycl::ext::intel::esimd;
namespace xesimd   = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

static constexpr int GROUP_SIZE_KQ = 32;
static constexpr int GROUP_SIZE_I4 = 128;

enum class Fmt { INT4_GS128, Q40_GS32, Q4K, Q5K, Q6K, Q8_0 };

static Fmt parse_fmt(const char* s) {
    if (!strcmp(s, "int4_gs128")) return Fmt::INT4_GS128;
    if (!strcmp(s, "q40_gs32"))   return Fmt::Q40_GS32;
    if (!strcmp(s, "Q4_K") || !strcmp(s, "q4k")) return Fmt::Q4K;
    if (!strcmp(s, "Q5_K") || !strcmp(s, "q5k")) return Fmt::Q5K;
    if (!strcmp(s, "Q6_K") || !strcmp(s, "q6k")) return Fmt::Q6K;
    if (!strcmp(s, "Q8_0") || !strcmp(s, "q80")) return Fmt::Q8_0;
    fprintf(stderr, "unknown fmt %s\n", s); std::exit(2);
}
static const char* fmt_name(Fmt f) {
    switch (f) {
      case Fmt::INT4_GS128: return "int4_gs128";
      case Fmt::Q40_GS32:   return "q40_gs32";
      case Fmt::Q4K: return "Q4_K";
      case Fmt::Q5K: return "Q5_K";
      case Fmt::Q6K: return "Q6_K";
      case Fmt::Q8_0: return "Q8_0";
    }
    return "?";
}
static int group_size_of(Fmt f) { return f == Fmt::INT4_GS128 ? GROUP_SIZE_I4 : GROUP_SIZE_KQ; }

static inline double now_us() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() * 1e-3;
}
template <typename T>
static T* usm_dev(sycl::queue& q, size_t n) {
    T* p = sycl::malloc_device<T>(n, q);
    if (!p) { fprintf(stderr, "malloc failed\n"); std::exit(1); }
    return p;
}

// ─── SIMD weight converters (same as MoE variant A/C) ───────────────────────

// Q4_0 repack: 16 B/group layout (byte k.lo=e[k], byte k.hi=e[k+16]) →
//              interleaved u4 (byte j = e[2j] | e[2j+1]<<4) — required for oneDNN u4.
static sycl::event convert_q40_repack(sycl::queue& q, const uint8_t* src,
                                       uint8_t* dst, size_t N_rows, int K_dim)
{
    constexpr int GS = 32, BPG = 16;
    auto launch = [&](auto gpth_c) {
        constexpr int GPTH = decltype(gpth_c)::value;
        constexpr int BPT = GPTH * BPG;
        const int gpr = K_dim / GS;
        const size_t tpr = gpr / GPTH;
        const size_t N_th = N_rows * tpr;
        return q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(N_th),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                using namespace esimd_ns;
                size_t tid = (size_t)id[0];
                size_t row = tid / tpr;
                size_t g0  = (tid % tpr) * GPTH;
                size_t off = row * (size_t)(K_dim/2) + g0 * BPG;
                simd<uint8_t, BPT> in = block_load<uint8_t, BPT>(src + off);
                simd<uint8_t, BPT> lo = in & (uint8_t)0x0F;
                simd<uint8_t, BPT> hi = (in >> 4) & (uint8_t)0x0F;
                simd<uint8_t, BPT> out;
                #pragma unroll
                for (int g = 0; g < GPTH; g++) {
                    auto g_lo = lo.template select<BPG, 1>(g * BPG);
                    auto g_hi = hi.template select<BPG, 1>(g * BPG);
                    simd<uint8_t, 8> lo_e = g_lo.template select<8, 2>(0);
                    simd<uint8_t, 8> lo_o = g_lo.template select<8, 2>(1);
                    simd<uint8_t, 8> hi_e = g_hi.template select<8, 2>(0);
                    simd<uint8_t, 8> hi_o = g_hi.template select<8, 2>(1);
                    out.template select<8, 1>(g * BPG + 0) =
                        lo_e | simd<uint8_t, 8>(lo_o << 4);
                    out.template select<8, 1>(g * BPG + 8) =
                        hi_e | simd<uint8_t, 8>(hi_o << 4);
                }
                block_store<uint8_t, BPT>(dst + off, out);
            });
        });
    };
    const int gpr = K_dim / GS;
    if (gpr >= 32) return launch(std::integral_constant<int, 32>{});
    if (gpr >= 16) return launch(std::integral_constant<int, 16>{});
    return launch(std::integral_constant<int, 8>{});
}

// Q4_K full dequant → fp16 (bakes scale and min into weight).
static sycl::event convert_q4k_to_fp16(sycl::queue& q,
    const uint8_t* ql, const fp16* scale, const fp16* min_,
    fp16* dst, size_t N_rows, int K_dim)
{
    constexpr int VL = 512, GS = 32;
    const int cpr = K_dim / VL;
    const int nblk = K_dim / GS;
    const size_t N_th = N_rows * (size_t)cpr;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / cpr;
            size_t c0  = (tid % cpr) * VL;
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(
                ql + row * (K_dim/2) + c0/2);
            simd<fp16, VL> w;
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<fp16, VL/GS> sc = block_load<fp16, VL/GS>(scale + row * nblk + c0/GS);
            simd<fp16, VL/GS> mn = block_load<fp16, VL/GS>(min_  + row * nblk + c0/GS);
            #pragma unroll
            for (int g = 0; g < VL/GS; g++) {
                fp16 scg = sc[g], mng = mn[g];
                w.template select<GS, 1>(g*GS) =
                    w.template select<GS, 1>(g*GS) * scg - mng;
            }
            block_store<fp16, VL>(dst + row * K_dim + c0, w);
        });
    });
}

// Q5_K dequant (pre-shuffled qh: 64-byte chunks hold 8 bit-planes stride-1).
static sycl::event convert_q5k_to_fp16(sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    const fp16* scale, const fp16* min_,
    fp16* dst, size_t N_rows, int K_dim)
{
    constexpr int VL = 512, GS = 32;
    const int cpr = K_dim / VL;
    const int nblk = K_dim / GS;
    const size_t N_th = N_rows * (size_t)cpr;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / cpr;
            size_t c0  = (tid % cpr) * VL;
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(
                ql + row * (K_dim/2) + c0/2);
            simd<fp16, VL> w;
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<uint8_t, 64> qh_data =
                block_load<uint8_t, 64>(qh + row * (K_dim/8) + c0/8);
            #pragma unroll
            for (int bit = 0; bit < 8; bit++) {
                simd<uint8_t, 64> ext = (qh_data >> bit) & (uint8_t)1;
                simd<fp16, 64> ef = ext;
                w.template select<64, 1>(bit * 64) += ef * (fp16)16.0f;
            }
            simd<fp16, VL/GS> sc = block_load<fp16, VL/GS>(scale + row * nblk + c0/GS);
            simd<fp16, VL/GS> mn = block_load<fp16, VL/GS>(min_  + row * nblk + c0/GS);
            #pragma unroll
            for (int g = 0; g < VL/GS; g++) {
                fp16 scg = sc[g], mng = mn[g];
                w.template select<GS, 1>(g*GS) =
                    w.template select<GS, 1>(g*GS) * scg - mng;
            }
            block_store<fp16, VL>(dst + row * K_dim + c0, w);
        });
    });
}

// Q6_K → signed int8.  GGML Q6_K is symmetric: q = (ql|qh<<4) − 32,
// so the output range is [-32, 31] and the full formula is
//   w = d * sc[g] * q        (no min term).
// oneDNN ingests this as s8 + K-grouped fp16 scale — EXACT, no approximation.
static sycl::event convert_q6k_to_s8(sycl::queue& q,
    const uint8_t* ql, const uint8_t* qh,
    int8_t* dst, size_t N_rows, int K_dim)
{
    constexpr int VL = 512;
    const int cpr = K_dim / VL;
    const size_t N_th = N_rows * (size_t)cpr;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N_th),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            size_t tid = (size_t)id[0];
            size_t row = tid / cpr;
            size_t c0  = (tid % cpr) * VL;
            simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(
                ql + row * (K_dim/2) + c0/2);
            simd<uint8_t, VL> w;    // unsigned 0..63 before subtract
            #pragma unroll
            for (int c = 0; c < VL/2/64; c++) {
                auto p = ql_data.template select<64, 1>(c * 64);
                w.template select<64, 2>(c*128 + 0) = p & (uint8_t)0x0F;
                w.template select<64, 2>(c*128 + 1) = (p >> 4) & (uint8_t)0x0F;
            }
            simd<uint8_t, 128> qh_data =
                block_load<uint8_t, 128>(qh + row * (K_dim/4) + c0/4);
            #pragma unroll
            for (int p2 = 0; p2 < 4; p2++) {
                simd<uint8_t, 128> ext = (qh_data >> (2*p2)) & (uint8_t)3;
                w.template select<128, 1>(p2 * 128) += ext << (uint8_t)4;
            }
            // Subtract 32 → signed int8 [-32, 31].  Bit-cast from u8 to s8.
            simd<int8_t, VL> s = w.template bit_cast_view<int8_t>() - (int8_t)32;
            block_store<int8_t, VL>(dst + row * K_dim + c0, s);
        });
    });
}

// ─── oneDNN primitive cache (one entry per M) ───────────────────────────────

struct OneDNNEntry {
    std::unique_ptr<dnnl::matmul::primitive_desc> pd;
    std::unique_ptr<dnnl::matmul> prim;
    dnnl::memory::desc src_md, wei_md, sc_md, zp_md, dst_md;
    bool has_scale = false;
    bool has_zp = false;
};

static std::unique_ptr<OneDNNEntry> build_primitive(
    dnnl::engine& eng, Fmt fmt, int M, int K, int N, int GS)
{
    using namespace dnnl;
    auto f16 = memory::data_type::f16;
    memory::data_type wdt;
    bool need_scale = true, need_zp = false;
    switch (fmt) {
      case Fmt::INT4_GS128: wdt = memory::data_type::u4; need_zp = true; break;
      case Fmt::Q40_GS32:   wdt = memory::data_type::u4; need_zp = true; break;
      case Fmt::Q4K: case Fmt::Q5K: wdt = f16; need_scale = false; break;
      case Fmt::Q6K:        wdt = memory::data_type::s8; break;  // (ql|qh<<4)-32, signed
      case Fmt::Q8_0:       wdt = memory::data_type::s8; break;
    }
    auto e = std::make_unique<OneDNNEntry>();
    e->src_md = memory::desc({M, K}, f16, memory::format_tag::ab);
    e->wei_md = memory::desc({K, N}, wdt, memory::format_tag::ba);   // [K,N] with K fast
    e->dst_md = memory::desc({M, N}, f16, memory::format_tag::ab);
    primitive_attr attr;
    attr.set_fpmath_mode(dnnl::fpmath_mode::any, true);
    if (need_scale) {
        e->sc_md = memory::desc({K / GS, N}, f16, memory::format_tag::ab);
        attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 1) | (1 << 0), {GS, 1}, f16);
        e->has_scale = true;
    }
    if (need_zp) {
        e->zp_md = memory::desc({1}, memory::data_type::u8, memory::format_tag::a);
        attr.set_zero_points(DNNL_ARG_WEIGHTS, 0, {}, memory::data_type::u8);
        e->has_zp = true;
    }
    e->pd = std::make_unique<matmul::primitive_desc>(
                eng, e->src_md, e->wei_md, e->dst_md, attr);
    e->prim = std::make_unique<matmul>(*e->pd);
    return e;
}

// ─── Runner ─────────────────────────────────────────────────────────────────
struct Runner {
    Fmt fmt;
    int M, K, N;
    sycl::queue q;
    dnnl::engine eng;
    std::unique_ptr<OneDNNEntry> prim;

    // Host-side quant weights (simulated; real data would be loaded from file)
    // Device buffers:
    fp16*    A_dev = nullptr;        // activation [M, K]
    fp16*    C_dev = nullptr;        // output [M, N]
    uint8_t* wt_src = nullptr;       // source weight in native format
    uint8_t* qh = nullptr;           // Q5_K/Q6_K qh
    fp16*    wscale = nullptr;       // [K/GS, N]
    fp16*    wmin   = nullptr;       // [K/GS, N]  Q4_K/Q5_K only (host-side, baked in convert)
    // Scratch for oneDNN:
    fp16*    scratch_fp16 = nullptr; // Q4_K/Q5_K
    uint8_t* scratch_u8   = nullptr; // q40 and Q6_K
    uint8_t* zp_buf = nullptr;       // single u8 = 8 for symmetric int4

    int group_size() const { return group_size_of(fmt); }

    void alloc_and_fill() {
        q = sycl::queue(sycl::gpu_selector_v,
                        sycl::property_list{sycl::property::queue::in_order{}});
        printf("Device : %s\n",
               q.get_device().get_info<sycl::info::device::name>().c_str());
        eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        const int GS = group_size();
        A_dev = usm_dev<fp16>(q, (size_t)M * K);
        C_dev = usm_dev<fp16>(q, (size_t)M * N);
        wscale = usm_dev<fp16>(q, (size_t)(K / GS) * N);
        if (fmt == Fmt::Q4K || fmt == Fmt::Q5K)
            wmin = usm_dev<fp16>(q, (size_t)(K / GS) * N);
        switch (fmt) {
          case Fmt::INT4_GS128: case Fmt::Q40_GS32:
          case Fmt::Q4K: case Fmt::Q5K: case Fmt::Q6K:
            wt_src = usm_dev<uint8_t>(q, (size_t)(K/2) * N); break;
          case Fmt::Q8_0:
            wt_src = usm_dev<uint8_t>(q, (size_t)K * N); break;
        }
        if (fmt == Fmt::Q5K) qh = usm_dev<uint8_t>(q, (size_t)(K/8) * N);
        if (fmt == Fmt::Q6K) qh = usm_dev<uint8_t>(q, (size_t)(K/4) * N);
        if (fmt == Fmt::Q4K || fmt == Fmt::Q5K)
            scratch_fp16 = usm_dev<fp16>(q, (size_t)K * N);
        if (fmt == Fmt::Q40_GS32 || fmt == Fmt::Q6K)
            scratch_u8 = usm_dev<uint8_t>(q, (fmt == Fmt::Q6K ? (size_t)K : (size_t)(K/2)) * N);
        if (fmt == Fmt::INT4_GS128 || fmt == Fmt::Q40_GS32) {
            zp_buf = sycl::malloc_shared<uint8_t>(1, q);
            zp_buf[0] = 8;
        }

        // Fill with random-looking data (symbolic — not exercising real values)
        std::mt19937 rng(42);
        auto fill_u8 = [&](uint8_t* p, size_t n) {
            std::vector<uint8_t> h(n);
            for (auto& v : h) v = (uint8_t)(rng() & 0xFF);
            q.memcpy(p, h.data(), n).wait();
        };
        auto fill_fp16 = [&](fp16* p, size_t n, float lo, float hi) {
            std::uniform_real_distribution<float> d(lo, hi);
            std::vector<fp16> h(n); for (auto& v : h) v = fp16(d(rng));
            q.memcpy(p, h.data(), n * sizeof(fp16)).wait();
        };
        fill_fp16(A_dev, (size_t)M * K, -0.05f, 0.05f);
        fill_u8(wt_src, fmt == Fmt::Q8_0 ? (size_t)K*N : (size_t)(K/2)*N);
        if (qh) fill_u8(qh, fmt == Fmt::Q5K ? (size_t)(K/8)*N : (size_t)(K/4)*N);
        fill_fp16(wscale, (size_t)(K/GS)*N, 0.001f, 0.01f);
        if (wmin) fill_fp16(wmin, (size_t)(K/GS)*N, -0.001f, 0.001f);
    }

    void convert_if_needed() {
        switch (fmt) {
          case Fmt::INT4_GS128: case Fmt::Q8_0: break;
          case Fmt::Q40_GS32:
            convert_q40_repack(q, wt_src, scratch_u8, N, K); break;
          case Fmt::Q4K:
            convert_q4k_to_fp16(q, wt_src, wscale, wmin, scratch_fp16, N, K); break;
          case Fmt::Q5K:
            convert_q5k_to_fp16(q, wt_src, qh, wscale, wmin, scratch_fp16, N, K); break;
          case Fmt::Q6K:
            convert_q6k_to_s8(q, wt_src, qh, (int8_t*)scratch_u8, N, K); break;
        }
    }

    void build_prim() {
        prim = build_primitive(eng, fmt, M, K, N, group_size());
    }

    void execute() {
        using namespace dnnl;
        dnnl::stream s = dnnl::sycl_interop::make_stream(eng, q);
        auto src_mem = memory(prim->src_md, eng, A_dev);
        auto dst_mem = memory(prim->dst_md, eng, C_dev);
        void* w_ptr = nullptr;
        switch (fmt) {
          case Fmt::INT4_GS128: w_ptr = wt_src; break;
          case Fmt::Q40_GS32: case Fmt::Q6K: w_ptr = scratch_u8; break;
          case Fmt::Q4K: case Fmt::Q5K: w_ptr = scratch_fp16; break;
          case Fmt::Q8_0: w_ptr = wt_src; break;
        }
        auto wei_mem = memory(prim->wei_md, eng, w_ptr);
        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, wei_mem},
            {DNNL_ARG_DST, dst_mem},
        };
        memory sc_mem, zp_mem;
        if (prim->has_scale) {
            sc_mem = memory(prim->sc_md, eng, wscale);
            args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = sc_mem;
        }
        if (prim->has_zp) {
            zp_mem = memory(prim->zp_md, eng, zp_buf);
            args[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS] = zp_mem;
        }
        prim->prim->execute(s, args);
    }

    double run_once() {
        double t = now_us();
        convert_if_needed();
        execute();
        q.wait();
        return now_us() - t;
    }

    double bench(int iters) {
        // Warmup
        run_once();
        double t = now_us();
        for (int i = 0; i < iters; i++) {
            convert_if_needed();
            execute();
        }
        q.wait();
        return (now_us() - t) / iters;
    }
};

int main(int argc, char** argv) {
    int M = (argc > 1) ? std::atoi(argv[1]) : 1024;
    int K = (argc > 2) ? std::atoi(argv[2]) : 2048;
    int N = (argc > 3) ? std::atoi(argv[3]) : 2048;
    Fmt f = (argc > 4) ? parse_fmt(argv[4]) : Fmt::Q4K;
    int iters = (argc > 5) ? std::atoi(argv[5]) : 100;

    printf("Dense quant GEMM  fmt=%s  M=%d K=%d N=%d  GS=%d  iters=%d\n",
           fmt_name(f), M, K, N, group_size_of(f), iters);

    Runner r{f, M, K, N, sycl::queue{}, {}, nullptr};  // queue() is explicit in newer DPC++
    r.alloc_and_fill();
    r.build_prim();
    double us = r.bench(iters);

    double flops = 2.0 * M * N * (double)K;
    double tflops = flops / us / 1e6;
    double wb = 0;
    switch (f) {
      case Fmt::INT4_GS128: case Fmt::Q40_GS32:
        wb = (double)(K/2) * N + 2.0 * (K/group_size_of(f)) * N; break;
      case Fmt::Q4K:
        wb = (double)(K/2) * N + 4.0 * (K/32) * N; break;
      case Fmt::Q5K:
        wb = (double)(K/2) * N + (double)(K/8) * N + 4.0 * (K/32) * N; break;
      case Fmt::Q6K:
        wb = (double)(K/2) * N + (double)(K/4) * N + 4.0 * (K/32) * N; break;
      case Fmt::Q8_0:
        wb = (double)K * N + 2.0 * (K/32) * N; break;
    }
    double ab = (double)M * K * 2 + (double)M * N * 2;
    double gbps = (wb + ab) / us / 1e3;

    printf("  %.3f ms  |  %.2f TFLOPS  |  %.1f GB/s\n", us / 1000.0, tflops, gbps);
    return 0;
}
