// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD element-wise kernels for LAIATH — vectorized with block_load/store.
//
// Skill: intel-esimd-base (block_load, vectorization, template params)
//
// Each thread processes ELEMS_PER_THREAD=64 contiguous float elements.
// block_load<float, 64> → compute → block_store<float, 64>
// For n=2048: 2048/64 = 32 threads (minimal overhead).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <initializer_list>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;

extern sycl::queue& get_queue();

static constexpr int EPT = 64; // elements per thread

// ============================================================================
// ESIMD Add: dst[i] = a[i] + b[i]
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_add(const float* a, const float* b, float* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> va = block_load<float, EPT>(a + base);
                        simd<float, EPT> vb = block_load<float, EPT>(b + base);
                        block_store<float, EPT>(dst + base, va + vb);
                    } else {
                        for (int i = base; i < n; i++) dst[i] = a[i] + b[i];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_add error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_add unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Mul: dst[i] = a[i] * b[i]
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_mul(const float* a, const float* b, float* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> va = block_load<float, EPT>(a + base);
                        simd<float, EPT> vb = block_load<float, EPT>(b + base);
                        block_store<float, EPT>(dst + base, va * vb);
                    } else {
                        for (int i = base; i < n; i++) dst[i] = a[i] * b[i];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_mul error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_mul error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_mul unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD SiLU: dst[i] = x[i] / (1 + exp(-x[i]))
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_silu(const float* x, float* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(x + base);
                        simd<float, EPT> result = v / (1.0f + exp(-v));
                        block_store<float, EPT>(dst + base, result);
                    } else {
                        for (int i = base; i < n; i++) {
                            float xi = x[i];
                            dst[i] = xi / (1.0f + sycl::exp(-xi));
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_silu error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_silu error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_silu unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Sigmoid: dst[i] = 1 / (1 + exp(-x[i]))
//
// Element i < n - n % EPT takes the EPT-wide block expression (esimd::exp), element i in the n % EPT tail the
// scalar expression 1 / (1 + sycl::exp(-x[i])); the split depends on n only, never on the launch shape.
// wide (default): the tail runs one element per work-item, work-item nfull + j -> element nfull * EPT + j
// (task 12-11-qwen38-flash-iq2-mtp: n = 48 / n = 1 ran as ONE work-item walking the whole tail serially,
// ~5-7 us per launch on B70). Same per-element expressions -> same result bits as the legacy launch.
// LAIATH_ESIMD_SIGMOID_WIDE=0 (rollback): the legacy launch, one work-item per EPT block incl. the tail.
// ============================================================================
static int esimd_sigmoid_launch(const float* x, float* dst, int n, bool wide)
{
    if (n <= 0) return 0;
    try {
        auto& queue = get_queue();
        const int nfull = n / EPT;
        const int nthreads = wide ? nfull + (n - nfull * EPT) : (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int id = (int)idx[0];
                    if (wide && id >= nfull) {
                        const int i = nfull * EPT + (id - nfull);
                        dst[i] = 1.0f / (1.0f + sycl::exp(-x[i]));
                        return;
                    }
                    int base = id * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(x + base);
                        block_store<float, EPT>(dst + base, 1.0f / (1.0f + exp(-v)));
                    } else {
                        for (int i = base; i < n; i++)
                            dst[i] = 1.0f / (1.0f + sycl::exp(-x[i]));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_sigmoid(const float* x, float* dst, int n)
{
    // tuning rollback switch (env-registry.md): read once.
    static const bool wide = [] {
        const char* e = std::getenv("LAIATH_ESIMD_SIGMOID_WIDE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return esimd_sigmoid_launch(x, dst, n, wide);
}

// Explicit launch shape (tests): mode 0 = legacy, 1 = wide tail; anything else -4.
extern "C" LAIATH_API
int laiath_esimd_sigmoid_mode(const float* x, float* dst, int n, int mode)
{
    if (mode != 0 && mode != 1) return -4;
    return esimd_sigmoid_launch(x, dst, n, mode == 1);
}

// ============================================================================
// ESIMD row-invariant sigmoid over [rows x width] (row-major, contiguous).
// One launch, grid rows x ceil(width/EPT). Each row reproduces the bits of a
// laiath_esimd_sigmoid(x + r*width, dst + r*width, width) call exactly: the
// same EPT vector-chunk / scalar-tail split relative to the row start and the
// same per-element expressions. Used by the batched (m-row) decode-order path
// so that row r is bitwise equal to the seq=1 decode. dst may alias x: every
// element is read and written by the same thread only.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_sigmoid_rows(const float* x, float* dst, int rows, int width)
{
    if (rows <= 0 || width <= 0 || !x || !dst) return -4;
    try {
        auto& queue = get_queue();
        int tpr = (width + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<2>((size_t)rows, (size_t)tpr),
                [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const size_t roff = (size_t)idx[0] * (size_t)width;
                    const float* xr = x + roff;
                    float* dr = dst + roff;
                    int base = (int)idx[1] * EPT;
                    if (base + EPT <= width) {
                        simd<float, EPT> v = block_load<float, EPT>(xr + base);
                        block_store<float, EPT>(dr + base, 1.0f / (1.0f + exp(-v)));
                    } else {
                        for (int i = base; i < width; i++)
                            dr[i] = 1.0f / (1.0f + sycl::exp(-xr[i]));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_rows error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_rows unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD gated multiply: dst[i] = sigmoid(gate[i]) * x[i]  (round 5, MiniCPM5
// decode attention gate). One launch for laiath_esimd_sigmoid(gate, gate)
// followed by laiath_esimd_mul(gate, x, dst); same per-element expressions
// (1/(1+exp(-g)), then s*x); gate is NOT overwritten. dst may alias x: each
// thread loads its EPT block before storing it; no cross-thread dependency.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_sigmoid_mul(const float* gate, const float* x, float* dst, int n)
{
    if (n <= 0 || !gate || !x || !dst) return -4;
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> g = block_load<float, EPT>(gate + base);
                        simd<float, EPT> v = block_load<float, EPT>(x + base);
                        simd<float, EPT> s = 1.0f / (1.0f + exp(-g));
                        block_store<float, EPT>(dst + base, s * v);
                    } else {
                        for (int i = base; i < n; i++) {
                            float s = 1.0f / (1.0f + sycl::exp(-gate[i]));
                            dst[i] = s * x[i];
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD gated multiply with bf16 output (MiniCPM5 m=1 decode):
//   dst = f32_to_bf16_copy(sigmoid_mul(gate, x)), bit for bit, in one launch.
// Per element the f32 value is the same expression as laiath_esimd_sigmoid_mul
// (1/(1+exp(-g)), then s*x). The rounding mirrors laiath_esimd_f32_to_bf16_copy
// (esimd_elementwise_int4.cpp) chunk for chunk: both use EPT=64 chunks, so a
// full chunk uses the integer RNE of its bf16_store and the tail chunk uses
// the scalar sycl bfloat16 cast, exactly as the two-launch sequence does.
// The f32 result is not written. dst must not alias gate or x.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_sigmoid_mul_bf16out(const float* gate, const float* x, uint16_t* dst, int n)
{
    if (n <= 0 || !gate || !x || !dst) return -4;
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> g = block_load<float, EPT>(gate + base);
                        simd<float, EPT> v = block_load<float, EPT>(x + base);
                        simd<float, EPT> s = 1.0f / (1.0f + exp(-g));
                        simd<float, EPT> r = s * v;
                        // Integer RNE, same as bf16_store (esimd_elementwise_int4.cpp).
                        simd<uint32_t, EPT> bits = r.template bit_cast_view<uint32_t>();
                        simd<uint32_t, EPT> rnd = ((bits >> 16) & 1) + 0x7FFF;
                        bits = bits + rnd;
                        simd<uint16_t, EPT> out = (bits >> 16);
                        block_store<uint16_t, EPT>(dst + base, out);
                    } else {
                        for (int i = base; i < n; i++) {
                            float s = 1.0f / (1.0f + sycl::exp(-gate[i]));
                            float r = s * x[i];
                            sycl::ext::oneapi::bfloat16 bv =
                                static_cast<sycl::ext::oneapi::bfloat16>(r);
                            dst[i] = sycl::bit_cast<uint16_t>(bv);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul_bf16out error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul_bf16out std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul_bf16out unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// S4 perf r4 (F3): gated multiply with a bf16 x input:
//   dst = sigmoid_mul(gate, bf16_to_f32_copy(x)), bit for bit, in one launch.
// x is widened by the exact `<< 16` (the bf16_load of laiath_esimd_bf16_to_f32_copy,
// esimd_elementwise_int4.cpp); the rest is the laiath_esimd_sigmoid_mul expression
// with the same EPT chunk / scalar-tail split. dst must not alias x or gate
// (x is u16, so dst rows would cover other threads' inputs).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_sigmoid_mul_bf16in(const float* gate, const uint16_t* x, float* dst, int n)
{
    if (n <= 0 || !gate || !x || !dst) return -4;
    {
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst), x0 = reinterpret_cast<uintptr_t>(x);
        const uintptr_t nn = (uintptr_t)n;
        if (d0 < x0 + nn * sizeof(uint16_t) && x0 < d0 + nn * sizeof(float)) {
            std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul_bf16in: dst overlaps x\n");
            return -4;
        }
    }
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> g = block_load<float, EPT>(gate + base);
                        simd<uint16_t, EPT> raw = block_load<uint16_t, EPT>(x + base);
                        simd<uint32_t, EPT> wb = raw;
                        wb = wb << 16;
                        simd<float, EPT> v = wb.template bit_cast_view<float>();
                        simd<float, EPT> s = 1.0f / (1.0f + exp(-g));
                        block_store<float, EPT>(dst + base, s * v);
                    } else {
                        for (int i = base; i < n; i++) {
                            float s = 1.0f / (1.0f + sycl::exp(-gate[i]));
                            float xv = sycl::bit_cast<float>((uint32_t)x[i] << 16);
                            dst[i] = s * xv;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul_bf16in error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul_bf16in std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_sigmoid_mul_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD SwiGLU: dst[i] = SiLU(gate[i]) * up[i]
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_swiglu(const float* gate, const float* up, float* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> g = block_load<float, EPT>(gate + base);
                        simd<float, EPT> u = block_load<float, EPT>(up + base);
                        simd<float, EPT> silu_g = g / (1.0f + exp(-g));
                        block_store<float, EPT>(dst + base, silu_g * u);
                    } else {
                        for (int i = base; i < n; i++) {
                            float gi = gate[i];
                            dst[i] = (gi / (1.0f + sycl::exp(-gi))) * up[i];
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu unknown foreign exception\n");
        return -3;
    }
}

// ESIMD-vectorized tanh helper using only `exp`, which IS overloaded for
// `simd<float, N>`. Using the identity `tanh(x) = 1 - 2/(exp(2x) + 1)`
// (numerically stable for large positive x; for large negative x compute
// `-tanh(-x)` to keep `exp` from blowing up). Saturate-clamp the
// argument to ±20 first — `tanh` is already within 1e-9 of ±1 there,
// and clamping prevents `exp(2x)` from overflowing fp32.
template <int N>
static inline sycl::ext::intel::esimd::simd<float, N>
esimd_tanhf(sycl::ext::intel::esimd::simd<float, N> x)
{
    using namespace sycl::ext::intel::esimd;
    // Clamp |x| <= 20 to keep exp finite and well-defined.
    simd_mask<N> pos = x >= 0.0f;
    simd<float, N> ax = x;
    ax.merge(-x, !pos);                    // |x|
    simd_mask<N> hi = ax > 20.0f;
    ax.merge(simd<float, N>(20.0f), hi);   // saturate to 20
    simd<float, N> e = exp(2.0f * ax);
    simd<float, N> t = 1.0f - 2.0f / (e + 1.0f);  // tanh(|x|), in [0, 1)
    // Restore sign.
    simd<float, N> r = t;
    r.merge(-t, !pos);
    return r;
}

// ============================================================================
// ESIMD GeGLU: dst[i] = gate[i] * gelu_tanh(up[i])
// where gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// (PyTorch's `gelu_pytorch_tanh` / `gelu(approximate="tanh")`).
// Used by Gemma 4's dense MLP and per-expert MoE FFNs.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_geglu(const float* gate, const float* up, float* dst, int n)
{
    constexpr float K_SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K_GELU_C         = 0.044715f;
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> g = block_load<float, EPT>(gate + base);
                        simd<float, EPT> u = block_load<float, EPT>(up + base);
                        simd<float, EPT> u2 = u * u;
                        simd<float, EPT> u3 = u2 * u;
                        simd<float, EPT> arg = K_SQRT_2_OVER_PI * (u + K_GELU_C * u3);
                        simd<float, EPT> th = esimd_tanhf<EPT>(arg);
                        simd<float, EPT> gelu_u = 0.5f * u * (1.0f + th);
                        block_store<float, EPT>(dst + base, g * gelu_u);
                    } else {
                        // Scalar tail. Compute tanh via clamped (1 - 2/(exp(2x)+1))
                        // for sign-preserving evaluation, matching the SIMD path's
                        // numerical behavior. sycl::tanh(float) is unsupported in
                        // ESIMD context.
                        for (int i = base; i < n; i++) {
                            float ui = up[i];
                            float arg = K_SQRT_2_OVER_PI * (ui + K_GELU_C * ui * ui * ui);
                            float ax = arg < 0.0f ? -arg : arg;
                            if (ax > 20.0f) ax = 20.0f;
                            float ev = sycl::exp(2.0f * ax);
                            float t  = 1.0f - 2.0f / (ev + 1.0f);
                            float th = arg < 0.0f ? -t : t;
                            float gu = 0.5f * ui * (1.0f + th);
                            dst[i] = gate[i] * gu;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_geglu error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_geglu error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_geglu unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// KD4 (task 12-08-inkling-2-mini-enable-s1-quality, design doc
// .laiath/tasks/12-08-inkling-2-mini-enable-s1-quality/kd/KD4-design.md):
// row-strided gated activation with a mode enum.
//
//   dst[r*inter + i] = act(gate[r*in_stride + i], up[r*in_stride + i])
//
//   GATED_ACT_SWIGLU (0): silu(g) * u (same simd expression as
//                         laiath_esimd_swiglu; gate_cap / up_cap ignored).
//   GATED_ACT_SITU   (1): gate_cap*tanh(g/gate_cap) * sigmoid(g)
//                         * (up_cap > 0 ? up_cap*tanh(u/up_cap) : u)
//                         (reference llama-graph LLM_FFN_SITU; HF
//                         Inkling2LoopSoftcappedSwiGLU: the sigmoid sees the
//                         raw gate). gate_cap must be > 0.
//
// The fused gate_up expert output [rows, 2*inter] (gate = first half) is
// passed as gate = gu, up = gu + inter, in_stride = 2*inter; separate planes
// pass in_stride = inter. One work-item = EPT contiguous columns of one row;
// no SLM, no barrier, no atomics, every dst element written by exactly one
// work-item. A tail chunk (inter % EPT != 0) runs the same simd<.,1> math,
// so a column's value does not depend on its chunk position or on rows.
// Contract (else -4, nothing launched): rows, inter > 0; in_stride >= inter;
// gate / up / dst 16-byte aligned, in_stride and inter multiples of 4 (every
// row base stays 16-byte aligned for block_load / block_store); dst does not
// overlap the gate or up span, except dst == gate or dst == up exactly with
// in_stride == inter (each work-item loads its block before storing it).
// ============================================================================
enum GatedActMode : int {
    GATED_ACT_SWIGLU = 0,
    GATED_ACT_SITU   = 1,
};

// tanh with a small-argument odd Taylor branch: esimd_tanhf's
// 1 - 2/(exp(2x)+1) loses relative precision as |x| -> 0 (cancellation);
// for |x| < 0.125 use x - x^3/3 + 2x^5/15 - 17x^7/315 (truncation < 2e-9 rel).
template <int N>
static inline sycl::ext::intel::esimd::simd<float, N>
esimd_tanhf_precise(sycl::ext::intel::esimd::simd<float, N> x)
{
    using namespace sycl::ext::intel::esimd;
    simd<float, N> t  = esimd_tanhf<N>(x);
    simd<float, N> x2 = x * x;
    simd<float, N> p  = x * (1.0f + x2 * (-1.0f / 3.0f + x2 * (2.0f / 15.0f + x2 * (-17.0f / 315.0f))));
    simd_mask<N> small = (x < 0.125f) & (x > -0.125f);
    t.merge(p, small);
    return t;
}

template <int MODE, int N>
static inline sycl::ext::intel::esimd::simd<float, N>
gated_act_vec(sycl::ext::intel::esimd::simd<float, N> g,
              sycl::ext::intel::esimd::simd<float, N> u,
              float gcap, float inv_gcap, float ucap, float inv_ucap)
{
    using namespace sycl::ext::intel::esimd;
    static_assert(MODE == GATED_ACT_SWIGLU || MODE == GATED_ACT_SITU, "unknown gated-act mode");
    if constexpr (MODE == GATED_ACT_SWIGLU) {
        simd<float, N> silu_g = g / (1.0f + exp(-g));
        return silu_g * u;
    } else {
        simd<float, N> sg  = 1.0f / (1.0f + exp(-g));
        simd<float, N> act = (gcap * esimd_tanhf_precise<N>(g * inv_gcap)) * sg;
        simd<float, N> uc  = u;
        if (ucap > 0.0f) uc = ucap * esimd_tanhf_precise<N>(u * inv_ucap);
        return act * uc;
    }
}

// I/O element helpers of submit_gated_act (WP-PERF-R10K, plan §29.2 C-ACTBF). The f32
// overloads are the plain block_load / block_store / scalar access the f32 entry always used.
// The bf16 (u16) overloads widen by `<< 16` (exact, same as bf16_load in
// esimd_elementwise_int4.cpp) and narrow with the integer RNE of bf16_store
// (esimd_elementwise_int4.cpp, the vector path of laiath_esimd_f32_to_bf16_copy). The
// scalar bf16 store (tail chunk, inter % EPT != 0) uses the same integer RNE, not the
// sycl bfloat16 cast. The f32 math between load and store is gated_act_vec unchanged.
template <int N>
static inline sycl::ext::intel::esimd::simd<float, N> ga_load(const float* p)
{
    return sycl::ext::intel::esimd::block_load<float, N>(p);
}
template <int N>
static inline sycl::ext::intel::esimd::simd<float, N> ga_load(const uint16_t* p)
{
    using namespace sycl::ext::intel::esimd;
    simd<uint16_t, N> raw = block_load<uint16_t, N>(p);
    simd<uint32_t, N> b = raw;
    b = b << 16;
    return b.template bit_cast_view<float>();
}
template <int N>
static inline void ga_store(float* p, sycl::ext::intel::esimd::simd<float, N> v)
{
    sycl::ext::intel::esimd::block_store<float, N>(p, v);
}
template <int N>
static inline void ga_store(uint16_t* p, sycl::ext::intel::esimd::simd<float, N> v)
{
    using namespace sycl::ext::intel::esimd;
    simd<uint32_t, N> bits = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> rnd = ((bits >> 16) & 1) + 0x7FFF;
    bits = bits + rnd;
    simd<uint16_t, N> out = (bits >> 16);
    block_store<uint16_t, N>(p, out);
}
static inline float ga_load1(const float* p, int i) { return p[i]; }
static inline float ga_load1(const uint16_t* p, int i)
{
    return sycl::bit_cast<float>((uint32_t)p[i] << 16);
}
static inline void ga_store1(float* p, int i, float v) { p[i] = v; }
static inline void ga_store1(uint16_t* p, int i, float v)
{
    uint32_t b = sycl::bit_cast<uint32_t>(v);
    b += ((b >> 16) & 1u) + 0x7FFFu;
    p[i] = (uint16_t)(b >> 16);
}

template <int MODE, typename T>
static void submit_gated_act(sycl::queue& q, const T* gate, const T* up, T* dst,
                             int rows, int inter, int in_stride, float gcap, float ucap)
{
    const int nchunk = (inter + EPT - 1) / EPT;
    const size_t total = (size_t)rows * (size_t)nchunk;
    const float inv_gcap = (gcap > 0.0f) ? 1.0f / gcap : 0.0f;
    const float inv_ucap = (ucap > 0.0f) ? 1.0f / ucap : 0.0f;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const size_t t = idx[0];
                const size_t r = t / (size_t)nchunk;
                const int base = (int)(t % (size_t)nchunk) * EPT;
                const T* gr = gate + r * (size_t)in_stride;
                const T* ur = up   + r * (size_t)in_stride;
                T*       dr = dst  + r * (size_t)inter;
                if (base + EPT <= inter) {
                    simd<float, EPT> g = ga_load<EPT>(gr + base);
                    simd<float, EPT> u = ga_load<EPT>(ur + base);
                    ga_store<EPT>(dr + base,
                        gated_act_vec<MODE, EPT>(g, u, gcap, inv_gcap, ucap, inv_ucap));
                } else {
                    for (int i = base; i < inter; i++) {
                        simd<float, 1> g1 = ga_load1(gr, i);
                        simd<float, 1> u1 = ga_load1(ur, i);
                        simd<float, 1> o = gated_act_vec<MODE, 1>(g1, u1, gcap, inv_gcap, ucap, inv_ucap);
                        ga_store1(dr, i, o[0]);
                    }
                }
            });
    });
}

// S4 perf r8 R1 (task 12-08-inkling-2-mini-enable-s4-perf): bf16-io geometry of
// submit_gated_act<MODE, uint16_t>. Step-1 microbench (PTL, rows 4096 x 1152 SITU): the u16
// form ran 806 us (33% BW) while the f32 form with the same math and twice the bytes ran
// 602 us, so the 16-bit load / widen / narrow / store regions, not the math, bound it.
// This form moves bf16 pairs as u32 words: one work-item loads NP words (2*NP elements) of
// gate and of up, widens the low half by `<< 16` and the high half by `& 0xFFFF0000`
// (== (w >> 16) << 16, the same exact widening), runs gated_act_vec<MODE, 2*NP> on the
// [even | odd] lane vector (element-wise math: a lane's value does not depend on its
// lane position), narrows each lane with the integer RNE of ga_store / bf16_store and packs
// the two bf16 back into one word. Every element is bit-identical to submit_gated_act<MODE,
// uint16_t> (K-T1 test_inkling2_r8_gated_act_pk_bitwise). A tail (inter % (2*NP) != 0)
// runs the same scalar path as submit_gated_act. No SLM, no barrier, every dst element
// written by exactly one work-item, which loads its blocks before storing (in-place as
// in the u16 entry).
template <int MODE, int NP>
static void submit_gated_act_pk(sycl::queue& q, const uint16_t* gate, const uint16_t* up, uint16_t* dst,
                                int rows, int inter, int in_stride, float gcap, float ucap)
{
    constexpr int E = 2 * NP;
    const int nchunk = (inter + E - 1) / E;
    const size_t total = (size_t)rows * (size_t)nchunk;
    const float inv_gcap = (gcap > 0.0f) ? 1.0f / gcap : 0.0f;
    const float inv_ucap = (ucap > 0.0f) ? 1.0f / ucap : 0.0f;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const size_t t = idx[0];
                const size_t r = t / (size_t)nchunk;
                const int base = (int)(t % (size_t)nchunk) * E;
                const uint16_t* gr = gate + r * (size_t)in_stride;
                const uint16_t* ur = up   + r * (size_t)in_stride;
                uint16_t*       dr = dst  + r * (size_t)inter;
                if (base + E <= inter) {
                    // base, in_stride and inter are multiples of 8: the word loads are aligned.
                    simd<uint32_t, NP> gw = block_load<uint32_t, NP>(reinterpret_cast<const uint32_t*>(gr + base));
                    simd<uint32_t, NP> uw = block_load<uint32_t, NP>(reinterpret_cast<const uint32_t*>(ur + base));
                    simd<uint32_t, E> gb;
                    simd<uint32_t, E> ub;
                    gb.template select<NP, 1>(0)  = gw << 16;
                    gb.template select<NP, 1>(NP) = gw & 0xFFFF0000u;
                    ub.template select<NP, 1>(0)  = uw << 16;
                    ub.template select<NP, 1>(NP) = uw & 0xFFFF0000u;
                    simd<float, E> g = gb.template bit_cast_view<float>();
                    simd<float, E> u = ub.template bit_cast_view<float>();
                    simd<float, E> o = gated_act_vec<MODE, E>(g, u, gcap, inv_gcap, ucap, inv_ucap);
                    simd<uint32_t, E> bits = o.template bit_cast_view<uint32_t>();
                    simd<uint32_t, E> rnd = ((bits >> 16) & 1) + 0x7FFF;
                    bits = bits + rnd;
                    simd<uint32_t, NP> lo = bits.template select<NP, 1>(0);
                    simd<uint32_t, NP> hi = bits.template select<NP, 1>(NP);
                    simd<uint32_t, NP> packed = (hi & 0xFFFF0000u) | (lo >> 16);
                    block_store<uint32_t, NP>(reinterpret_cast<uint32_t*>(dr + base), packed);
                } else {
                    for (int i = base; i < inter; i++) {
                        simd<float, 1> g1 = ga_load1(gr, i);
                        simd<float, 1> u1 = ga_load1(ur, i);
                        simd<float, 1> o = gated_act_vec<MODE, 1>(g1, u1, gcap, inv_gcap, ucap, inv_ucap);
                        ga_store1(dr, i, o[0]);
                    }
                }
            });
    });
}

#ifdef LAIATH_GATED_ACT_NEGCTRL
// Negative control (KD4 design doc field 10): mode 7 must fail the static_assert.
template void submit_gated_act<7, float>(sycl::queue&, const float*, const float*, float*, int, int, int, float, float);
template void submit_gated_act<7, uint16_t>(sycl::queue&, const uint16_t*, const uint16_t*, uint16_t*, int, int, int, float, float);
#endif

extern "C" LAIATH_API
int laiath_esimd_gated_act(const float* gate, const float* up, float* dst,
                           int rows, int inter, int in_stride, int mode,
                           float gate_cap, float up_cap)
{
    if (!gate || !up || !dst || rows <= 0 || inter <= 0 || in_stride < inter
        || (in_stride % 4) != 0 || (inter % 4) != 0
        || ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up)
             | reinterpret_cast<uintptr_t>(dst)) & 15u) != 0
        || (mode != GATED_ACT_SWIGLU && mode != GATED_ACT_SITU)
        || (mode == GATED_ACT_SITU && !(gate_cap > 0.0f))) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gated_act: invalid call mode=%d rows=%d inter=%d in_stride=%d gate_cap=%g\n",
            mode, rows, inter, in_stride, (double)gate_cap);
        return -4;
    }
    // Overlap guard: spans in elements, compared as byte addresses.
    const uintptr_t in_span = ((size_t)(rows - 1) * (size_t)in_stride + (size_t)inter) * sizeof(float);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t d1 = d0 + (size_t)rows * (size_t)inter * sizeof(float);
    for (const float* src : {gate, up}) {
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(src);
        const uintptr_t s1 = s0 + in_span;
        const bool exact_inplace = (src == dst && in_stride == inter);
        if (!exact_inplace && d0 < s1 && s0 < d1) {
            std::fprintf(stderr, "[LAIATH] esimd_gated_act: dst overlaps an input span\n");
            return -4;
        }
    }
    try {
        auto& queue = get_queue();
        if (mode == GATED_ACT_SWIGLU) {
            submit_gated_act<GATED_ACT_SWIGLU>(queue, gate, up, dst, rows, inter, in_stride, gate_cap, up_cap);
        } else {
            submit_gated_act<GATED_ACT_SITU>(queue, gate, up, dst, rows, inter, in_stride, gate_cap, up_cap);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// WP-PERF-R10K (task 12-08-inkling-2-mini-enable-s1-perf, plan §29.2 C-ACTBF):
// laiath_esimd_gated_act with bf16 (u16) gate / up / dst.
//
//   dst = f32_to_bf16_copy(gated_act(bf16_to_f32_copy(gate), bf16_to_f32_copy(up)))
//
// bit for bit over the whole input domain: the widening is the exact `<< 16`, the
// f32 math is the same gated_act_vec<MODE, EPT> body with the same EPT chunking per
// row (submit_gated_act<MODE, uint16_t>), and the narrowing is the integer RNE of
// bf16_store (vector path of laiath_esimd_f32_to_bf16_copy). The tail chunk
// (inter % 64 != 0, never reached at Inkling-2 inter 1152) uses the same integer RNE;
// laiath_esimd_f32_to_bf16_copy uses its scalar sycl cast only on the global tail of
// a flat array whose length is not a multiple of 64.
// Existing entry considered (C-NEWFFI): laiath_esimd_gated_act takes f32 pointers; a
// dtype argument would change its signature for the decode caller and three tests,
// and keeping it would cost the two widening copies and the narrowing copy this entry
// removes from the MoE prefill chain.
// Contract (else -4, nothing launched): as laiath_esimd_gated_act, with u16 elements:
// in_stride and inter multiples of 8 (every row base 16-byte aligned), gate / up / dst
// 16-byte aligned, overlap spans counted in u16 elements.
// ============================================================================
// Argument contract of the bf16-io entries (u16 and the r8 packed form); prints and returns
// false on a bad call. Body moved verbatim from laiath_esimd_gated_act_bf16io (S4 perf r8 R1).
static bool gated_act_bf16io_args_ok(const uint16_t* gate, const uint16_t* up, uint16_t* dst,
                                     int rows, int inter, int in_stride, int mode, float gate_cap)
{
    if (!gate || !up || !dst || rows <= 0 || inter <= 0 || in_stride < inter
        || (in_stride % 8) != 0 || (inter % 8) != 0
        || ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up)
             | reinterpret_cast<uintptr_t>(dst)) & 15u) != 0
        || (mode != GATED_ACT_SWIGLU && mode != GATED_ACT_SITU)
        || (mode == GATED_ACT_SITU && !(gate_cap > 0.0f))) {
        std::fprintf(stderr,
            "[LAIATH] esimd_gated_act_bf16io: invalid call mode=%d rows=%d inter=%d in_stride=%d gate_cap=%g\n",
            mode, rows, inter, in_stride, (double)gate_cap);
        return false;
    }
    // Overlap guard: spans in u16 elements, compared as byte addresses.
    const uintptr_t in_span = ((size_t)(rows - 1) * (size_t)in_stride + (size_t)inter) * sizeof(uint16_t);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t d1 = d0 + (size_t)rows * (size_t)inter * sizeof(uint16_t);
    for (const uint16_t* src : {gate, up}) {
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(src);
        const uintptr_t s1 = s0 + in_span;
        const bool exact_inplace = (src == dst && in_stride == inter);
        if (!exact_inplace && d0 < s1 && s0 < d1) {
            std::fprintf(stderr, "[LAIATH] esimd_gated_act_bf16io: dst overlaps an input span\n");
            return false;
        }
    }
    return true;
}

extern "C" LAIATH_API
int laiath_esimd_gated_act_bf16io(const uint16_t* gate, const uint16_t* up, uint16_t* dst,
                                  int rows, int inter, int in_stride, int mode,
                                  float gate_cap, float up_cap)
{
    if (!gated_act_bf16io_args_ok(gate, up, dst, rows, inter, in_stride, mode, gate_cap)) return -4;
    try {
        auto& queue = get_queue();
        if (mode == GATED_ACT_SWIGLU) {
            submit_gated_act<GATED_ACT_SWIGLU, uint16_t>(queue, gate, up, dst, rows, inter, in_stride, gate_cap, up_cap);
        } else {
            submit_gated_act<GATED_ACT_SITU, uint16_t>(queue, gate, up, dst, rows, inter, in_stride, gate_cap, up_cap);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act_bf16io error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act_bf16io std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act_bf16io unknown foreign exception\n");
        return -3;
    }
}

// S4 perf r8 R1: laiath_esimd_gated_act_bf16io with the packed-word geometry
// (submit_gated_act_pk, 128 elements per work-item); same arguments, same contract (-4)
// and bit-identical output. The u16 entry stays for its other callers and as the test reference.
extern "C" LAIATH_API
int laiath_esimd_gated_act_bf16io_pk(const uint16_t* gate, const uint16_t* up, uint16_t* dst,
                                     int rows, int inter, int in_stride, int mode,
                                     float gate_cap, float up_cap)
{
    if (!gated_act_bf16io_args_ok(gate, up, dst, rows, inter, in_stride, mode, gate_cap)) return -4;
    try {
        auto& queue = get_queue();
        if (mode == GATED_ACT_SWIGLU) {
            submit_gated_act_pk<GATED_ACT_SWIGLU, 64>(queue, gate, up, dst, rows, inter, in_stride, gate_cap, up_cap);
        } else {
            submit_gated_act_pk<GATED_ACT_SITU, 64>(queue, gate, up, dst, rows, inter, in_stride, gate_cap, up_cap);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act_bf16io_pk error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act_bf16io_pk std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gated_act_bf16io_pk unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// KD6 (task 12-08-inkling-2-mini-enable-s1-quality, design doc
// .laiath/tasks/12-08-inkling-2-mini-enable-s1-quality/kd/KD6-design.md):
// per-head L2 clip with an optional pre-norm scale and an optional per-token
// post multiplier (Inkling-2 q / k / rel_states clip + log scale).
//
//   y = x[t,h,:] * (scale ? scale[h,:] : 1)
//   y = y * min(threshold / (||y||_2 + 1e-6), 1)
//   out[t,h,:] = tau ? y * tau[t] : y
//
// Existing entry considered and rejected: laiath_esimd_rms_norm{,_mt} always
// divides by the RMS (no clamp mode, no pre-norm scale, no per-token post
// multiplier); a clamp mode there would change a hot kernel of every arch.
//
// One work-item per (t, h) row: the whole row (DIM f32) is one simd vector,
// the sum of squares is a fixed-shape tree reduce, so a row's output depends
// only on its own inputs (R2R bit-exact, n_tokens-invariant). No SLM, no
// barrier, no atomics; each out row is written by exactly one work-item,
// after its full load (so out == x exactly is allowed).
// DIM in {16, 128} (Inkling-2 rel_states / q, k); other dims return -1.
// ============================================================================
// OutT = float: laiath_inkling2_l2clip_scale_f32. OutT = uint16_t (S4 perf r4, F4): the same f32 row `y`,
// narrowed to bf16 by ga_store's integer RNE, which is the expression of laiath_f32_to_bf16
// (element_wise.cpp: bits + 0x7FFF + ((bits >> 16) & 1), then >> 16, NaN included), so the bf16-out
// instance equals l2clip f32 followed by laiath_f32_to_bf16 bit for bit. The f32 math is shared source.
template <int DIM, typename OutT = float>
static void submit_l2clip(sycl::queue& q, const float* x, OutT* out, const float* scale,
                          const float* tau, float threshold, int n_tokens, int n_heads)
{
    static_assert(DIM % 16 == 0 && DIM >= 16 && DIM <= 256, "l2clip DIM must be a multiple of 16 in [16, 256]");
    const size_t rows = (size_t)n_tokens * (size_t)n_heads;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(rows),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const size_t r = idx[0];
                const size_t t = r / (size_t)n_heads;
                const size_t hd = r % (size_t)n_heads;
                simd<float, DIM> y = block_load<float, DIM>(x + r * DIM);
                if (scale) y = y * block_load<float, DIM>(scale + hd * DIM);
                const simd<float, DIM> sq = y * y;
                const float ss = reduce<float>(sq, std::plus<>());
                const float ratio = threshold / (sycl::sqrt(ss) + 1e-6f);
                if (ratio < 1.0f) y = y * ratio; // else min(.,1) = 1: y unchanged

                if (tau) y = y * tau[t];
                ga_store<DIM>(out + r * DIM, y);
            });
    });
}

#ifdef LAIATH_L2CLIP_NEGCTRL
// Negative control (KD6 design doc field 10): DIM 24 must fail the static_assert.
template void submit_l2clip<24>(sycl::queue&, const float*, float*, const float*, const float*, float, int, int);
#endif

extern "C" LAIATH_API
int laiath_inkling2_l2clip_scale_f32(const float* x, float* out, const float* scale, const float* tau,
                                     float threshold, int n_tokens, int n_heads, int dim)
{
    const uintptr_t misalign = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)
                                | reinterpret_cast<uintptr_t>(scale)) & 15u;
    if (!x || !out || n_tokens <= 0 || n_heads <= 0 || (dim != 16 && dim != 128)
        || !(threshold > 0.0f) || misalign != 0) {
        std::fprintf(stderr,
            "[LAIATH] inkling2_l2clip: invalid call n_tokens=%d n_heads=%d dim=%d threshold=%g\n",
            n_tokens, n_heads, dim, (double)threshold);
        return -1;
    }
    // out must be x exactly or not overlap it.
    const uintptr_t bytes = (uintptr_t)n_tokens * (uintptr_t)n_heads * (uintptr_t)dim * sizeof(float);
    const uintptr_t x0 = reinterpret_cast<uintptr_t>(x), o0 = reinterpret_cast<uintptr_t>(out);
    if (x0 != o0 && o0 < x0 + bytes && x0 < o0 + bytes) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip: out partially overlaps x\n");
        return -1;
    }
    try {
        auto& queue = get_queue();
        if (dim == 128) {
            submit_l2clip<128>(queue, x, out, scale, tau, threshold, n_tokens, n_heads);
        } else {
            submit_l2clip<16>(queue, x, out, scale, tau, threshold, n_tokens, n_heads);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip unknown foreign exception\n");
        return -3;
    }
}

// S4 perf r4 (F4): l2clip with bf16 output. Equals laiath_inkling2_l2clip_scale_f32(x, tmp, ...) followed by
// laiath_f32_to_bf16(tmp, out, n_tokens*n_heads*dim) bit for bit (see submit_l2clip). The f32 result is not
// written. out must not overlap x at all (a bf16 row is half a f32 row, so in place would let row r overwrite
// input of a row another work-item has not loaded yet).
extern "C" LAIATH_API
int laiath_inkling2_l2clip_scale_f32_bf16out(const float* x, uint16_t* out, const float* scale, const float* tau,
                                             float threshold, int n_tokens, int n_heads, int dim)
{
    const uintptr_t misalign = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)
                                | reinterpret_cast<uintptr_t>(scale)) & 15u;
    if (!x || !out || n_tokens <= 0 || n_heads <= 0 || (dim != 16 && dim != 128)
        || !(threshold > 0.0f) || misalign != 0) {
        std::fprintf(stderr,
            "[LAIATH] inkling2_l2clip_bf16out: invalid call n_tokens=%d n_heads=%d dim=%d threshold=%g\n",
            n_tokens, n_heads, dim, (double)threshold);
        return -1;
    }
    const uintptr_t n = (uintptr_t)n_tokens * (uintptr_t)n_heads * (uintptr_t)dim;
    const uintptr_t x0 = reinterpret_cast<uintptr_t>(x), o0 = reinterpret_cast<uintptr_t>(out);
    if (o0 < x0 + n * sizeof(float) && x0 < o0 + n * sizeof(uint16_t)) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip_bf16out: out overlaps x\n");
        return -1;
    }
    try {
        auto& queue = get_queue();
        if (dim == 128) {
            submit_l2clip<128, uint16_t>(queue, x, out, scale, tau, threshold, n_tokens, n_heads);
        } else {
            submit_l2clip<16, uint16_t>(queue, x, out, scale, tau, threshold, n_tokens, n_heads);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip_bf16out error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip_bf16out std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] inkling2_l2clip_bf16out unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Logit Softcap (in-place): dst[i] = softcap * tanh(dst[i] / softcap)
// Used by Gemma 4 to cap final logits at +/- softcap (= 30.0 in 26B-A4B)
// before sampling. Reads and writes the same buffer.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_logit_softcap(float* dst, float softcap, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        const float inv = 1.0f / softcap;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(dst + base);
                        simd<float, EPT> th = esimd_tanhf<EPT>(v * inv);
                        simd<float, EPT> r = softcap * th;
                        block_store<float, EPT>(dst + base, r);
                    } else {
                        for (int i = base; i < n; i++) {
                            float xv = dst[i] * inv;
                            float ax = xv < 0.0f ? -xv : xv;
                            if (ax > 20.0f) ax = 20.0f;
                            float ev = sycl::exp(2.0f * ax);
                            float t  = 1.0f - 2.0f / (ev + 1.0f);
                            dst[i] = softcap * (xv < 0.0f ? -t : t);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_logit_softcap error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_logit_softcap error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_logit_softcap unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Inkling2 MessageGate combine (S4 perf round 2, WP-PF2-KERNEL K1):
//   out = (tanh(gg) * msg + 1 * h) + (-1) * (tanh(gf) * h)
// One launch for the tail of message_gate_rows (inkling2_loop/driver.rs):
//   logit_softcap(gf, 1); logit_softcap(gg, 1); mul(gf, h, gt); mul(gg, msg, out);
//   scaled_add(out, h, 1); scaled_add(out, gt, -1)
// bit for bit. It uses the same EPT = 64 chunks as laiath_esimd_logit_softcap and
// laiath_esimd_mul, so a full chunk takes esimd_tanhf<EPT> and the last partial
// chunk takes the softcap scalar tail formula, exactly as the chain does. The
// softcap scale, its inverse and the +1 / -1 add scales are kernel arguments (as
// in the chain), never compile-time constants the backend could fold.
// The products tf*h and tg*msg are rounded on their own, as the chain's mul
// kernels round them: the vector path issues them as inline-vISA `mul`, the
// scalar tail passes them through an XOR with a kernel-argument zero, so neither
// can be contracted into the following add (a mad rounds once, the chain twice).
// The adds keep the chain's `dst + scale * src` form; with scale +/-1 the product
// is exact, so mad or mul+add give the same bits.
// gf and gg are read only (the chain overwrote them in place; message_gate_rows
// reads neither afterwards). out must not overlap any input (-4). Each thread
// owns one EPT chunk and loads all of it before it stores: no SLM, no
// cross-thread dependency. Tests: gpu_inkling2_msggate_ult.rs (bitwise vs the
// chain), pytorch_reference_test.rs, gpu_r2r_determinism_test.rs.
// ============================================================================
namespace ink2_msggate {
using namespace sycl::ext::intel::esimd;

ESIMD_INLINE simd<float, 16> mul16_nc(simd<float, 16> a, simd<float, 16> b)
{
#ifdef __SYCL_DEVICE_ONLY__
    simd<float, 16> r;
    __asm__ volatile("mul (M1, 16) %0 %1 %2\n"
                     : "=rw"(r.data_ref())
                     : "rw"(a.data_ref()), "rw"(b.data_ref()));
    return r;
#else
    return a * b;
#endif
}

template <int N>
ESIMD_INLINE simd<float, N> mul_nc(simd<float, N> a, simd<float, N> b)
{
    static_assert(N % 16 == 0, "ink2_msggate::mul_nc: N must be a multiple of 16");
    simd<float, N> r;
#pragma unroll
    for (int k = 0; k < N / 16; ++k) {
        simd<float, 16> ak = a.template select<16, 1>(16 * k);
        simd<float, 16> bk = b.template select<16, 1>(16 * k);
        r.template select<16, 1>(16 * k) = mul16_nc(ak, bk);
    }
    return r;
}

// a * b rounded on its own: z is a kernel argument that is always 0.
ESIMD_INLINE float mul1_nc(float a, float b, uint32_t z)
{
    return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(a * b) ^ z);
}

// The scalar tail of laiath_esimd_logit_softcap, verbatim.
ESIMD_INLINE float softcap_tail(float v, float softcap, float inv)
{
    float xv = v * inv;
    float ax = xv < 0.0f ? -xv : xv;
    if (ax > 20.0f) ax = 20.0f;
    float ev = sycl::exp(2.0f * ax);
    float t  = 1.0f - 2.0f / (ev + 1.0f);
    return softcap * (xv < 0.0f ? -t : t);
}
} // namespace ink2_msggate

extern "C" LAIATH_API
int laiath_inkling2_message_gate_combine_f32(const float* gf, const float* gg, const float* h,
                                             const float* msg, float* out, int n)
{
    if (n <= 0 || !gf || !gg || !h || !msg || !out) return -4;
    {
        const uintptr_t o0 = reinterpret_cast<uintptr_t>(out);
        const uintptr_t o1 = o0 + (uintptr_t)n * sizeof(float);
        for (const float* p : {gf, gg, h, msg}) {
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(p);
            const uintptr_t a1 = a0 + (uintptr_t)n * sizeof(float);
            if (a0 < o1 && o0 < a1) {
                std::fprintf(stderr, "[LAIATH] inkling2_message_gate_combine: out overlaps an input\n");
                return -4;
            }
        }
    }
    try {
        auto& queue = get_queue();
        const int nthreads = (n + EPT - 1) / EPT;
        // Read through volatile so the values reach the kernel as runtime
        // arguments: a `const uint32_t z = 0u` is a constant expression the
        // compiler folds (the XOR barrier vanished and the scalar tail became
        // mad(h, tg, msg) / mad(o, -tf, h) in the PTL ISA).
        volatile float one_v = 1.0f;
        volatile uint32_t zero_v = 0u;
        const float softcap = one_v;         // message_gate_rows: logit_softcap(.., 1.0)
        const float inv = 1.0f / softcap;    // as laiath_esimd_logit_softcap computes it
        const float s_pos = one_v;           // scaled_add(out, h, 1.0)
        const float s_neg = -softcap;        // scaled_add(out, gt, -1.0)
        const uint32_t z = zero_v;
        queue.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> vf = block_load<float, EPT>(gf + base);
                        simd<float, EPT> vg = block_load<float, EPT>(gg + base);
                        simd<float, EPT> vh = block_load<float, EPT>(h + base);
                        simd<float, EPT> vm = block_load<float, EPT>(msg + base);
                        simd<float, EPT> thf = esimd_tanhf<EPT>(vf * inv);
                        simd<float, EPT> tf = softcap * thf;
                        simd<float, EPT> thg = esimd_tanhf<EPT>(vg * inv);
                        simd<float, EPT> tg = softcap * thg;
                        simd<float, EPT> gt = ink2_msggate::mul_nc<EPT>(tf, vh);
                        simd<float, EPT> o = ink2_msggate::mul_nc<EPT>(tg, vm);
                        o = o + s_pos * vh;
                        o = o + s_neg * gt;
                        block_store<float, EPT>(out + base, o);
                    } else {
                        for (int i = base; i < n; i++) {
                            const float hv = h[i];
                            const float tf = ink2_msggate::softcap_tail(gf[i], softcap, inv);
                            const float tg = ink2_msggate::softcap_tail(gg[i], softcap, inv);
                            const float gt = ink2_msggate::mul1_nc(tf, hv, z);
                            float o = ink2_msggate::mul1_nc(tg, msg[i], z);
                            o = o + s_pos * hv;
                            o = o + s_neg * gt;
                            out[i] = o;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_message_gate_combine error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_message_gate_combine std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] inkling2_message_gate_combine unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Mul-Scalar (in-place): dst[i] *= s
// Used by Gemma 4's per-layer scalar multiplication at end of each layer.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_mul_scalar(float* dst, float s, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> v = block_load<float, EPT>(dst + base);
                        block_store<float, EPT>(dst + base, v * s);
                    } else {
                        for (int i = base; i < n; i++) dst[i] *= s;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_mul_scalar error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_mul_scalar error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_mul_scalar unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD RMSNorm: dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
// One thread per row. Each row has ncols elements.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_rms_norm(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps)
{
    try {
        auto& queue = get_queue();

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int row = (int)idx[0];
                    const float* row_x = x + row * ncols;
                    float* row_dst = dst + row * ncols;

                    // Compute sum of squares via block_load chunks
                    float sq_sum = 0.0f;
                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            sq_sum += detail::sum<float, float, EPT>(v * v);
                        } else {
                            for (int i = c; i < ncols; i++) sq_sum += row_x[i] * row_x[i];
                        }
                    }

                    float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)ncols + eps);

                    // Apply normalization + weight
                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            block_store<float, EPT>(row_dst + c, v * rms_inv * w);
                        } else {
                            for (int i = c; i < ncols; i++)
                                row_dst[i] = row_x[i] * rms_inv * weight[i];
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD RMSNorm (multi-thread, f32-in -> f32-out): same math as
// laiath_esimd_rms_norm, different launch shape.
//
// Skill: esimd-lsc-slm (SLM partial-sum reduction + barriers),
//        intel-esimd-fuse (T=8 SLM-reduce structure, cf.
//        laiath_fused_add_rms_norm_bf16 in esimd_fused.cpp).
//
// PROBLEM (decode-close-loop anti-pattern F-F4): the single-work-item kernel
// above reduces all `ncols` scalars on ONE thread. At Gemma4 decode seq_len=1
// so nrows=1 -> the whole hidden-size (2816) reduction runs serially on one
// EU thread, launched ~331x/round, ~11 ms/round at <1% roofline.
//
// FIX (decode-opt F1, the shipped Qwen pattern): one workgroup per row with
// RMSN_T threads collaborating. nd_range<1>(nrows*T, T). Each thread reduces a
// round-robin subset of the EPT-chunks; partials combine in SLM; thread 0
// computes rms_inv and broadcasts it back through SLM; Pass 2 normalizes.
//
// Generality vs the bf16 reference: that kernel REQUIRES ncols % (T*EPT) == 0
// (Qwen hidden=2048 -> 2048/512=4). Gemma4 shapes violate that
// (hidden=2816 -> 5.5; head_dim=256 -> 0.5), so this variant distributes the
// `ncols/EPT` full chunks round-robin and lets thread 0 mop up a non-EPT
// scalar tail. Correct for ANY ncols>0 and ANY nrows>=1, so it is a strict
// drop-in superset of laiath_esimd_rms_norm (prefill seq_len>1 included).
//
// Math: f32 sum-of-squares, rms_inv = 1/sqrt(sq_sum/ncols + eps), out = x *
// rms_inv * weight — bit-for-bit the same ops as the single-thread kernel.
// Only the SUMMATION ORDER differs (tree-reduce across threads vs serial), so
// outputs may differ by ~1 ULP. Acceptable iff greedy argmax never flips.
// ============================================================================
static constexpr int RMSN_T = 8; // threads per row (workgroup size)

extern "C" LAIATH_API
int laiath_esimd_rms_norm_mt(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps)
{
    try {
        auto& queue = get_queue();
        constexpr int T = RMSN_T;
        const int n_full_chunks = ncols / EPT;      // whole EPT-sized chunks
        const int tail_start = n_full_chunks * EPT; // first scalar-tail index

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)nrows * T),
                                  sycl::range<1>(T)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    // SLM: [0, T) floats for partial sq_sums; slot T broadcasts
                    // rms_inv from thread 0 to all threads in Pass 2.
                    constexpr int SLM_FLOATS = T + 1;
                    slm_init(SLM_FLOATS * (int)sizeof(float));

                    const int row = (int)it.get_group(0);
                    const int tid = (int)it.get_local_id(0);
                    const float* row_x = x + (size_t)row * ncols;
                    float* row_dst = dst + (size_t)row * ncols;

                    // --- Pass 1: sum of squares over this thread's chunks ----
                    float partial_sq = 0.0f;
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                        partial_sq += detail::sum<float, float, EPT>(v * v);
                    }
                    // Thread 0 owns the non-EPT scalar tail (deterministic; in
                    // practice empty for hidden=2816 and head_dim=256).
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++)
                            partial_sq += row_x[i] * row_x[i];
                    }

                    {
                        simd<float, 1> pv = partial_sq;
                        slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                    }
                    barrier();

                    // Thread 0 reduces partials -> rms_inv -> SLM slot [T].
                    if (tid == 0) {
                        simd<float, T> parts = slm_block_load<float, T>(0);
                        float total = reduce<float>(parts, std::plus<>());
                        float rms_inv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                        simd<float, 1> rv = rms_inv;
                        slm_block_store<float, 1>((uint32_t)(T * sizeof(float)), rv);
                    }
                    barrier();

                    float rms_inv;
                    {
                        simd<float, 1> rv =
                            slm_block_load<float, 1>((uint32_t)(T * sizeof(float)));
                        rms_inv = rv[0];
                    }

                    // --- Pass 2: normalize + weight -> dst -------------------
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                        simd<float, EPT> w = block_load<float, EPT>(weight + c);
                        block_store<float, EPT>(row_dst + c, v * rms_inv * w);
                    }
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++)
                            row_dst[i] = row_x[i] * rms_inv * weight[i];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Muse-Glimmer decode RMSNorm, one row of width 6656 (f32 in/out). Muse-only
// entry; serves exactly nrows == 1, ncols == 6656 and returns -1 with no launch
// for any other shape or for a pointer that is not 16-byte aligned, so the
// caller falls back to laiath_esimd_rms_norm_mt.
//
// One work-group of MGRN_T = 16 threads. Thread t owns the contiguous slice
// [t*416, t*416 + 416) (6 blocks of 64 floats + 1 of 32). It loads its x and
// weight slices once into registers (both before the barrier, so the weight
// latency overlaps the reduction), writes its sum of squares to SLM slot t,
// one barrier, then every thread loads the 16 partials and reduces them in the
// same fixed order, so all threads hold the bit-identical rms_inv with no
// second barrier. Output = x * rms_inv * w from the registers (x read once).
//
// Determinism: fixed slice ownership, fixed in-register sum order, fixed
// 16-way SLM reduce order; no atomics. Bit-exact run to run.
// Numerics: same per-element ops as rms_norm_mt (f32, 1/sqrt(sum/ncols + eps),
// x * rms_inv * w); only the summation order of the sum of squares differs.
// Race surface: SLM slot t is written by thread t only, read by all after the
// barrier. dst may alias x: each thread reads its whole x slice before the
// barrier and writes only that slice after it. dst must not overlap weight.
// OOB surface: the slices tile [0, 6656) exactly (16 * 416 == 6656, asserted).
// ============================================================================
namespace mg_rmsn {
static constexpr int N = 6656;

template <int T>
inline void launch(sycl::queue& queue, const float* x, const float* weight,
                   float* dst, float eps) {
    static_assert(N % T == 0, "mg_rmsn: T must divide 6656");
    constexpr int PER = N / T;         // floats per thread
    constexpr int K64 = PER / 64;      // whole 64-float blocks per thread
    constexpr int TL = PER % 64;       // tail block (power of two below)
    static_assert(PER * T == N, "mg_rmsn: slices must tile the row");
    static_assert(TL == 0 || TL == 8 || TL == 16 || TL == 32,
                  "mg_rmsn: tail block must be 8, 16 or 32 floats");
    static_assert(T <= 64, "mg_rmsn: ESIMD work-group with barrier is at most 64");
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(T), sycl::range<1>(T)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                slm_init(T * (int)sizeof(float));
                const int tid = (int)it.get_local_id(0);
                const int o = tid * PER;
                simd<float, PER> v;
                simd<float, PER> w;
#pragma unroll
                for (int k = 0; k < K64; k++) {
                    v.template select<64, 1>(k * 64) = block_load<float, 64>(x + o + k * 64);
                    w.template select<64, 1>(k * 64) = block_load<float, 64>(weight + o + k * 64);
                }
                if constexpr (TL > 0) {
                    v.template select<TL, 1>(K64 * 64) = block_load<float, TL>(x + o + K64 * 64);
                    w.template select<TL, 1>(K64 * 64) = block_load<float, TL>(weight + o + K64 * 64);
                }
                const float ps = detail::sum<float, float, PER>(v * v);
                {
                    simd<float, 1> pv = ps;
                    slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                }
                barrier();
                simd<float, T> parts = slm_block_load<float, T>(0);
                const float total = reduce<float>(parts, std::plus<>());
                const float rms_inv = 1.0f / sycl::sqrt(total / (float)N + eps);
                v = v * rms_inv * w;
#pragma unroll
                for (int k = 0; k < K64; k++)
                    block_store<float, 64>(dst + o + k * 64, v.template select<64, 1>(k * 64));
                if constexpr (TL > 0)
                    block_store<float, TL>(dst + o + K64 * 64, v.template select<TL, 1>(K64 * 64));
            });
    });
}
} // namespace mg_rmsn

static constexpr int MGRN_T = 16; // threads of the one work-group

extern "C" LAIATH_API
int laiath_muse_glimmer_rms_norm_f32_6656(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps)
{
    if (nrows != 1 || ncols != mg_rmsn::N || x == nullptr || weight == nullptr || dst == nullptr)
        return -1;
    if (((uintptr_t)x & 15u) != 0 || ((uintptr_t)weight & 15u) != 0 || ((uintptr_t)dst & 15u) != 0)
        return -1;
    try {
        mg_rmsn::launch<MGRN_T>(get_queue(), x, weight, dst, eps);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_rms_norm_f32_6656 error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_rms_norm_f32_6656 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_rms_norm_f32_6656 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Muse-Glimmer verify RMSNorm, nrows rows of width 6656 (f32 in/out). Muse-only
// entry for the speculative verify forward; serves nrows >= 1, ncols == 6656
// and returns -1 with no launch for any other shape or for a pointer that is
// not 16-byte aligned.
//
// Row r of the output is bit-identical to laiath_muse_glimmer_rms_norm_f32_6656
// on row r alone: work-group r runs the mg_rmsn::launch body unchanged (same
// MGRN_T = 16 threads, same 416-float slice per thread, same in-register sum,
// same 16-way SLM reduce, same rms_inv and v * rms_inv * w expressions); only
// the row base x + r*6656 / dst + r*6656 differs. It is a separate copy so the
// one-row decode kernel is not recompiled. The bit equality is checked per row
// and per row position by gpu_muse_glimmer_verify_rows_test (rms_norm tests).
//
// Determinism: as mg_rmsn (fixed slices, fixed orders, no atomics); a row's
// result does not depend on nrows or on the other rows.
// Race surface: SLM slot t of work-group r is written by thread t of that group
// only; work-groups do not share SLM. dst may alias x (each thread reads its
// whole slice before the barrier and writes only that slice after it); dst
// must not overlap weight.
// OOB surface: work-group r touches only [r*6656, (r+1)*6656) of x and dst.
// ============================================================================
namespace mg_rmsn_rows {
static constexpr int N = mg_rmsn::N;

template <int T>
inline void launch(sycl::queue& queue, const float* x, const float* weight,
                   float* dst, int nrows, float eps) {
    static_assert(N % T == 0, "mg_rmsn_rows: T must divide 6656");
    constexpr int PER = N / T;
    constexpr int K64 = PER / 64;
    constexpr int TL = PER % 64;
    static_assert(PER * T == N, "mg_rmsn_rows: slices must tile the row");
    static_assert(TL == 0 || TL == 8 || TL == 16 || TL == 32,
                  "mg_rmsn_rows: tail block must be 8, 16 or 32 floats");
    static_assert(T <= 64, "mg_rmsn_rows: ESIMD work-group with barrier is at most 64");
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)T * (size_t)nrows), sycl::range<1>(T)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                slm_init(T * (int)sizeof(float));
                const int tid = (int)it.get_local_id(0);
                const size_t rb = (size_t)it.get_group(0) * (size_t)N;
                const float* xr = x + rb;
                float* dr = dst + rb;
                const int o = tid * PER;
                simd<float, PER> v;
                simd<float, PER> w;
#pragma unroll
                for (int k = 0; k < K64; k++) {
                    v.template select<64, 1>(k * 64) = block_load<float, 64>(xr + o + k * 64);
                    w.template select<64, 1>(k * 64) = block_load<float, 64>(weight + o + k * 64);
                }
                if constexpr (TL > 0) {
                    v.template select<TL, 1>(K64 * 64) = block_load<float, TL>(xr + o + K64 * 64);
                    w.template select<TL, 1>(K64 * 64) = block_load<float, TL>(weight + o + K64 * 64);
                }
                const float ps = detail::sum<float, float, PER>(v * v);
                {
                    simd<float, 1> pv = ps;
                    slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                }
                barrier();
                simd<float, T> parts = slm_block_load<float, T>(0);
                const float total = reduce<float>(parts, std::plus<>());
                const float rms_inv = 1.0f / sycl::sqrt(total / (float)N + eps);
                v = v * rms_inv * w;
#pragma unroll
                for (int k = 0; k < K64; k++)
                    block_store<float, 64>(dr + o + k * 64, v.template select<64, 1>(k * 64));
                if constexpr (TL > 0)
                    block_store<float, TL>(dr + o + K64 * 64, v.template select<TL, 1>(K64 * 64));
            });
    });
}
} // namespace mg_rmsn_rows

extern "C" LAIATH_API
int laiath_muse_glimmer_verify_rms_norm_f32_6656(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps)
{
    if (nrows < 1 || ncols != mg_rmsn_rows::N || x == nullptr || weight == nullptr || dst == nullptr)
        return -1;
    if (((uintptr_t)x & 15u) != 0 || ((uintptr_t)weight & 15u) != 0 || ((uintptr_t)dst & 15u) != 0)
        return -1;
    try {
        mg_rmsn_rows::launch<MGRN_T>(get_queue(), x, weight, dst, nrows, eps);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_verify_rms_norm_f32_6656 error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_verify_rms_norm_f32_6656 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_verify_rms_norm_f32_6656 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// S4 perf r4 (F2): two RMSNorms written side by side into a strided row.
//   group r <  m: dst[r*dst_ld + c]                = rms_norm_mt row r   of x0
//   group r >= m: dst[(r-m)*dst_ld + ncols + c]    = rms_norm_mt row r-m of x1
// Per group this is a copy of the laiath_esimd_rms_norm_mt body above (RMSN_T
// threads, same EPT chunk round-robin, same SLM partials + thread-0 reduce<>,
// same rms_inv expression, same thread-0 scalar tail, same v * rms_inv * w);
// only the row source and destination addresses differ, so each output row is
// bitwise equal to rms_norm_mt into a contiguous buffer. It is a separate copy
// (not a shared template) so the hot rms_norm_mt instance is not recompiled.
// Replaces rms_norm_mt(x0) + rms_norm_mt(x1) + transpose [2][m][ncols] ->
// [m][2][ncols] (inkling2 message gate cat) with dst_ld = 2*ncols.
// dst_ld >= 2*ncols (the two halves of an output row and different rows never
// overlap); dst must not overlap x0 or x1 (Pass 2 re-reads the source row).
// x0 or x1 may be null (not both): that half is not written (inkling2 sliding
// gates normalise x0 once and only the message half per gate, F2b).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_rms_norm_mt_pair_ld(
    const float* x0, const float* x1, const float* weight, float* dst,
    int m, int ncols, float eps, int dst_ld)
{
    if (m <= 0 || ncols <= 0) return 0;
    if ((!x0 && !x1) || !weight || !dst || dst_ld < 2 * ncols) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt_pair_ld: invalid call m=%d ncols=%d dst_ld=%d\n",
                     m, ncols, dst_ld);
        return -4;
    }
    {
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst);
        const uintptr_t d1 = d0 + ((uintptr_t)(m - 1) * (uintptr_t)dst_ld + 2u * (uintptr_t)ncols) * sizeof(float);
        const uintptr_t xb = (uintptr_t)m * (uintptr_t)ncols * sizeof(float);
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(x0), a1 = reinterpret_cast<uintptr_t>(x1);
        if ((x0 && d0 < a0 + xb && a0 < d1) || (x1 && d0 < a1 + xb && a1 < d1)) {
            std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt_pair_ld: dst overlaps a source\n");
            return -4;
        }
    }
    try {
        auto& queue = get_queue();
        constexpr int T = RMSN_T;
        const int n_full_chunks = ncols / EPT;      // whole EPT-sized chunks
        const int tail_start = n_full_chunks * EPT; // first scalar-tail index
        const int n0 = x0 ? m : 0;                  // groups of the x0 half
        const int ngroups = n0 + (x1 ? m : 0);

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)ngroups * T),
                                  sycl::range<1>(T)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    constexpr int SLM_FLOATS = T + 1;
                    slm_init(SLM_FLOATS * (int)sizeof(float));

                    const int g = (int)it.get_group(0);
                    const int tid = (int)it.get_local_id(0);
                    const bool second = g >= n0;
                    const int row = second ? g - n0 : g;
                    const float* row_x = (second ? x1 : x0) + (size_t)row * ncols;
                    float* row_dst = dst + (size_t)row * (size_t)dst_ld + (second ? (size_t)ncols : 0);

                    // --- Pass 1: sum of squares over this thread's chunks ----
                    float partial_sq = 0.0f;
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                        partial_sq += detail::sum<float, float, EPT>(v * v);
                    }
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++)
                            partial_sq += row_x[i] * row_x[i];
                    }

                    {
                        simd<float, 1> pv = partial_sq;
                        slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                    }
                    barrier();

                    if (tid == 0) {
                        simd<float, T> parts = slm_block_load<float, T>(0);
                        float total = reduce<float>(parts, std::plus<>());
                        float rms_inv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                        simd<float, 1> rv = rms_inv;
                        slm_block_store<float, 1>((uint32_t)(T * sizeof(float)), rv);
                    }
                    barrier();

                    float rms_inv;
                    {
                        simd<float, 1> rv =
                            slm_block_load<float, 1>((uint32_t)(T * sizeof(float)));
                        rms_inv = rv[0];
                    }

                    // --- Pass 2: normalize + weight -> dst -------------------
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                        simd<float, EPT> w = block_load<float, EPT>(weight + c);
                        block_store<float, EPT>(row_dst + c, v * rms_inv * w);
                    }
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++)
                            row_dst[i] = row_x[i] * rms_inv * weight[i];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt_pair_ld error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt_pair_ld std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_mt_pair_ld unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD FUSED residual-add + RMSNorm (f32-in -> f32-out): the f32 analogue of
// laiath_fused_add_rms_norm_bf16 (esimd_fused.cpp), built on the EXACT
// SLM-reduce structure of laiath_esimd_rms_norm_mt above.
//
// Skill: intel-esimd-fuse (T=8 SLM-reduce fused add+rmsnorm, cf. the bf16
//        reference), esimd-lsc-slm (SLM partial-sum reduce + barriers),
//        xe2-nbarrier-pipelining (workgroup barrier ordering of the two passes).
//
// Computes, per row:
//   s = hidden[i] + addend[i]            // residual add
//   hidden[i] = s                        // stored back (consumed by later ops)
//   normed[i] = s * rms_inv * weight[i], rms_inv = 1/sqrt(mean(s^2)+eps)
//
// Replaces the (laiath_esimd_add(hidden,addend,hidden) THEN
// laiath_esimd_rms_norm_mt(hidden,weight,normed)) pair with ONE launch. The
// separate add would write `hidden` to DRAM and the norm would re-read it;
// fusing keeps the post-add value in registers across Pass 1, eliminating
// one launch + one full hidden re-read (~-16.7% traffic on this site).
//
// BIT-IDENTITY (anti-pattern F-F1): sq_sum is accumulated on the SAME
// post-add value `s` that is stored to `hidden`. All-f32, so there is NO
// rounding subtlety — `s` is exactly what a later `block_load(hidden)` would
// return. Pass 2 RE-READS `hidden` (now == s) after the barrier rather than
// caching `s` in registers, so the result is bit-for-bit identical to the
// separate add+rms_norm_mt pair (same ops, same round-robin summation order,
// same thread-0 scalar tail). The re-read also makes the kernel correct when
// `normed` aliases `hidden` (in-place fuse site B): Pass 1 finishes writing
// the post-add value to `hidden` and the barrier publishes it before Pass 2
// overwrites with the normed result.
//
// Generality matches _mt: distributes the ncols/EPT full chunks round-robin
// and lets thread 0 mop up any non-EPT scalar tail. Correct for ANY ncols>0
// and ANY nrows>=1.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_fused_add_rms_norm_f32(
    float* hidden,              // [nrows, ncols] f32, in/out (residual add stored back)
    const float* addend,        // [nrows, ncols] f32, read
    const float* weight,        // [ncols] f32, read
    float* normed,              // [nrows, ncols] f32, write (may alias hidden)
    int nrows, int ncols, float eps)
{
    try {
        auto& queue = get_queue();
        constexpr int T = RMSN_T;
        const int n_full_chunks = ncols / EPT;      // whole EPT-sized chunks
        const int tail_start = n_full_chunks * EPT; // first scalar-tail index

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)nrows * T),
                                  sycl::range<1>(T)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    // SLM: [0, T) floats for partial sq_sums; slot T broadcasts
                    // rms_inv from thread 0 to all threads in Pass 2.
                    constexpr int SLM_FLOATS = T + 1;
                    slm_init(SLM_FLOATS * (int)sizeof(float));

                    const int row = (int)it.get_group(0);
                    const int tid = (int)it.get_local_id(0);
                    float* row_hidden = hidden + (size_t)row * ncols;
                    const float* row_addend = addend + (size_t)row * ncols;
                    float* row_normed = normed + (size_t)row * ncols;

                    // --- Pass 1: residual add (store back) + sum of squares --
                    float partial_sq = 0.0f;
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> vh = block_load<float, EPT>(row_hidden + c);
                        simd<float, EPT> va = block_load<float, EPT>(row_addend + c);
                        simd<float, EPT> s = vh + va;
                        block_store<float, EPT>(row_hidden + c, s);
                        partial_sq += detail::sum<float, float, EPT>(s * s);
                    }
                    // Thread 0 owns the non-EPT scalar tail (deterministic; in
                    // practice empty for hidden=2816 and head_dim=256).
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++) {
                            float s = row_hidden[i] + row_addend[i];
                            row_hidden[i] = s;
                            partial_sq += s * s;
                        }
                    }

                    {
                        simd<float, 1> pv = partial_sq;
                        slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                    }
                    barrier();

                    // Thread 0 reduces partials -> rms_inv -> SLM slot [T].
                    if (tid == 0) {
                        simd<float, T> parts = slm_block_load<float, T>(0);
                        float total = reduce<float>(parts, std::plus<>());
                        float rms_inv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                        simd<float, 1> rv = rms_inv;
                        slm_block_store<float, 1>((uint32_t)(T * sizeof(float)), rv);
                    }
                    barrier();

                    float rms_inv;
                    {
                        simd<float, 1> rv =
                            slm_block_load<float, 1>((uint32_t)(T * sizeof(float)));
                        rms_inv = rv[0];
                    }

                    // --- Pass 2: normalize the POST-ADD hidden + weight ------
                    // Re-read hidden (== post-add s, published by the barrier).
                    // Correct even when row_normed aliases row_hidden (site B).
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> s = block_load<float, EPT>(row_hidden + c);
                        simd<float, EPT> w = block_load<float, EPT>(weight + c);
                        block_store<float, EPT>(row_normed + c, s * rms_inv * w);
                    }
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++)
                            row_normed[i] = row_hidden[i] * rms_inv * weight[i];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_fused_add_rms_norm_f32 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_fused_add_rms_norm_f32 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_fused_add_rms_norm_f32 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// BF16-output variants — fuse the subsequent F32→BF16 cast kernel into
// the final store. Eliminates one kernel launch (~15–20 µs on Xe2) per
// call site. See task #83.
//
// BF16 bit layout: top 16 bits of the F32 bitwise representation, with
// nearest-even rounding bias. Matches laiath_f32_to_bf16 exactly.
// ============================================================================

static inline esimd::simd<uint16_t, EPT> f32_vec_to_bf16_vec(
    esimd::simd<float, EPT> v)
{
    esimd::simd<uint32_t, EPT> bits = v.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, EPT> bias = ((bits >> 16) & uint32_t(1)) + uint32_t(0x7FFFu);
    esimd::simd<uint32_t, EPT> rounded = (bits + bias) >> 16;
    // Pick the low 16 bits of each u32 lane as the BF16 output. The value
    // fits in [0, 0xFFFF] after `>> 16`, so this is an exact narrow. Using
    // a bit_cast_view + stride-2 select is portable across ESIMD versions
    // and avoids relying on implicit narrow-assignment behavior, which
    // zeroed the result on 2025.3 for this helper.
    auto view = rounded.template bit_cast_view<uint16_t>();
    return view.template select<EPT, 2>(0);
}

// ----------------------------------------------------------------------------
// ESIMD SwiGLU with BF16 output:
//   dst[i] = f32_to_bf16( SiLU(gate[i]) * up[i] )
// Replaces the `laiath_esimd_swiglu + laiath_f32_to_bf16(act_f32, act_bf16)`
// pair in the dense / dflash MLP path.
// ----------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_swiglu_bf16_out(
    const float* gate, const float* up, unsigned short* dst, int n)
{
    try {
        auto& queue = get_queue();
        int nthreads = (n + EPT - 1) / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * EPT;
                    if (base + EPT <= n) {
                        simd<float, EPT> g = block_load<float, EPT>(gate + base);
                        simd<float, EPT> u = block_load<float, EPT>(up + base);
                        simd<float, EPT> silu_g = g / (1.0f + exp(-g));
                        simd<float, EPT> act = silu_g * u;
                        simd<uint16_t, EPT> act_bf16 = f32_vec_to_bf16_vec(act);
                        block_store<uint16_t, EPT>(dst + base, act_bf16);
                    } else {
                        for (int i = base; i < n; i++) {
                            float gi = gate[i];
                            float act_f = (gi / (1.0f + sycl::exp(-gi))) * up[i];
                            uint32_t bits = sycl::bit_cast<uint32_t>(act_f);
                            uint32_t bias = 0x7FFFu + ((bits >> 16) & 1u);
                            dst[i] = static_cast<unsigned short>((bits + bias) >> 16);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_bf16_out error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_bf16_out error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_swiglu_bf16_out unknown foreign exception\n");
        return -3;
    }
}

// ----------------------------------------------------------------------------
// ESIMD RMSNorm with BF16 output:
//   dst[i] = f32_to_bf16( x[i] * rsqrt(mean(x^2) + eps) * weight[i] )
// Replaces the `laiath_esimd_rms_norm + laiath_f32_to_bf16` pair used
// around every input_norm / post_attn_norm / output_norm in dense.rs
// and forward_dflash.rs.
// ----------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_rms_norm_bf16_out(
    const float* x, const float* weight, unsigned short* dst,
    int nrows, int ncols, float eps)
{
    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int row = (int)idx[0];
                    const float* row_x = x + row * ncols;
                    unsigned short* row_dst = dst + row * ncols;

                    float sq_sum = 0.0f;
                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            sq_sum += detail::sum<float, float, EPT>(v * v);
                        } else {
                            for (int i = c; i < ncols; i++) sq_sum += row_x[i] * row_x[i];
                        }
                    }

                    float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)ncols + eps);

                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            simd<float, EPT> normed = v * rms_inv * w;
                            simd<uint16_t, EPT> bf16_out = f32_vec_to_bf16_vec(normed);
                            block_store<uint16_t, EPT>(row_dst + c, bf16_out);
                        } else {
                            for (int i = c; i < ncols; i++) {
                                float normed = row_x[i] * rms_inv * weight[i];
                                uint32_t bits = sycl::bit_cast<uint32_t>(normed);
                                uint32_t bias = 0x7FFFu + ((bits >> 16) & 1u);
                                row_dst[i] = static_cast<unsigned short>((bits + bias) >> 16);
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_bf16_out error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_bf16_out error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_rms_norm_bf16_out unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD FUSED residual-add + RMSNorm, f32 hidden in/out -> BF16 normed out.
//
// The dtype-crossed sibling of the two kernels it is assembled from:
//   * `laiath_esimd_fused_add_rms_norm_f32` (above) — same T=8 SLM
//     partial-sum-reduce structure, same round-robin chunk distribution,
//     same thread-0 scalar tail, same f32 residual-add stored back to
//     `hidden`. ONLY the Pass-2 store differs.
//   * `laiath_esimd_rms_norm_bf16_out` (above) — same `f32_vec_to_bf16_vec`
//     round-to-nearest-even narrowing on the final normed value.
//
// Skill: intel-esimd-fuse (S-105, T=8 SLM-reduce fused add+rmsnorm),
//        esimd-lsc-slm (S-103, SLM partial-sum reduce + barriers),
//        xe2-nbarrier-pipelining (S-109, workgroup barrier ordering).
//
// Computes, per row:
//   s = hidden[i] + addend[i]            // f32 residual add
//   hidden[i] = s                        // stored back (f32; later ops read it)
//   normed[i] = bf16(s * rms_inv * weight[i]), rms_inv = 1/sqrt(mean(s^2)+eps)
//
// WHY a third variant instead of reusing one of the two: DFlash2's draft
// forward keeps its residual stream in f32 (`hidden_f32`) but every
// downstream consumer of the norm output is a bf16-in GEMV
// (`quant_matvec_bf16in_kq_m` / oneDNN bf16 matmul), so the pre-fuse
// sequence is `laiath_esimd_add(hidden, x, hidden)` THEN
// `laiath_esimd_rms_norm_bf16_out(hidden, w, normed_bf16)`. The bf16 fused
// kernel in esimd_fused.cpp wants a bf16 residual stream (wrong dtype for
// hidden, and lossy); the f32 fused kernel emits f32 normed (which would
// re-introduce the separate f32->bf16 cast this call site already avoids).
//
// NUMERICS — NOT bit-identical to the pre-fuse pair, by construction:
//   * The residual add and the stored-back `hidden` ARE bit-identical (plain
//     f32 add, same values, stored before the barrier).
//   * `sq_sum` is NOT: `laiath_esimd_rms_norm_bf16_out` is the
//     single-work-item-per-row kernel and accumulates all `ncols/EPT` chunk
//     partials SERIALLY on one thread; this kernel splits them round-robin
//     across T=8 threads and tree-reduces the 8 partials. Same operations,
//     different summation order -> `rms_inv` can differ by ~1 ULP, and the
//     bf16 narrowing of `s * rms_inv * weight` can therefore flip the last
//     bf16 mantissa bit on a value sitting exactly on a rounding boundary.
//     Expected magnitude: <= 1 bf16 ULP (2^-7 = 7.8e-3 relative), 0 for
//     the vast majority of lanes. Verified + quantified by
//     `tests/fused_add_rms_norm_f32_bf16out_parity.rs`; the accept-rate
//     guard (`test_dflash2_accept_guard_qwen38`) is the real gate.
//
// ALIASING: `normed` is bf16 and `hidden` is f32 — they are always distinct
// allocations, so unlike the f32 sibling there is no in-place fuse site to
// support. Pass 2 still RE-READS `hidden` (rather than caching `s` in
// registers) to keep register pressure at the sibling's level: each thread
// holds only one live simd<float,EPT> triple, and the re-read hits L1/L2
// (the workgroup's whole row footprint is `ncols*4` B).
//
// RACE SURFACE: SLM slot [tid] is written only by thread `tid` and read only
// by thread 0 after `barrier()`; slot [T] is written only by thread 0 and
// read by all after the second `barrier()`. Pass 2's `hidden` re-read only
// touches chunks this same thread wrote in Pass 1, so it needs no
// cross-thread visibility guarantee beyond the barriers already present.
//
// GENERALITY: distributes the `ncols/EPT` whole chunks round-robin and lets
// thread 0 mop up any non-EPT scalar tail — correct for ANY ncols>0 and ANY
// nrows>=1. Requires `ncols` EVEN for the 64-wide u16 `block_store` base
// (`normed + row*ncols`) to stay 4-byte aligned, the same precondition
// `laiath_esimd_rms_norm_bf16_out` documents.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_fused_add_rms_norm_f32_bf16out(
    float* hidden,              // [nrows, ncols] f32, in/out (residual add stored back)
    const float* addend,        // [nrows, ncols] f32, read
    const float* weight,        // [ncols] f32, read
    unsigned short* normed,     // [nrows, ncols] bf16, write (never aliases hidden)
    int nrows, int ncols, float eps)
{
    try {
        auto& queue = get_queue();
        constexpr int T = RMSN_T;
        const int n_full_chunks = ncols / EPT;      // whole EPT-sized chunks
        const int tail_start = n_full_chunks * EPT; // first scalar-tail index

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)nrows * T),
                                  sycl::range<1>(T)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    // SLM: [0, T) floats for partial sq_sums; slot T broadcasts
                    // rms_inv from thread 0 to all threads in Pass 2.
                    constexpr int SLM_FLOATS = T + 1;
                    slm_init(SLM_FLOATS * (int)sizeof(float));

                    const int row = (int)it.get_group(0);
                    const int tid = (int)it.get_local_id(0);
                    float* row_hidden = hidden + (size_t)row * ncols;
                    const float* row_addend = addend + (size_t)row * ncols;
                    unsigned short* row_normed = normed + (size_t)row * ncols;

                    // --- Pass 1: residual add (store back) + sum of squares --
                    float partial_sq = 0.0f;
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> vh = block_load<float, EPT>(row_hidden + c);
                        simd<float, EPT> va = block_load<float, EPT>(row_addend + c);
                        simd<float, EPT> s = vh + va;
                        block_store<float, EPT>(row_hidden + c, s);
                        partial_sq += detail::sum<float, float, EPT>(s * s);
                    }
                    // Thread 0 owns the non-EPT scalar tail (deterministic).
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++) {
                            float s = row_hidden[i] + row_addend[i];
                            row_hidden[i] = s;
                            partial_sq += s * s;
                        }
                    }

                    {
                        simd<float, 1> pv = partial_sq;
                        slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                    }
                    barrier();

                    // Thread 0 reduces partials -> rms_inv -> SLM slot [T].
                    if (tid == 0) {
                        simd<float, T> parts = slm_block_load<float, T>(0);
                        float total = reduce<float>(parts, std::plus<>());
                        float rms_inv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                        simd<float, 1> rv = rms_inv;
                        slm_block_store<float, 1>((uint32_t)(T * sizeof(float)), rv);
                    }
                    barrier();

                    float rms_inv;
                    {
                        simd<float, 1> rv =
                            slm_block_load<float, 1>((uint32_t)(T * sizeof(float)));
                        rms_inv = rv[0];
                    }

                    // --- Pass 2: normalize the POST-ADD hidden -> BF16 -------
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> s = block_load<float, EPT>(row_hidden + c);
                        simd<float, EPT> w = block_load<float, EPT>(weight + c);
                        simd<uint16_t, EPT> out = f32_vec_to_bf16_vec(s * rms_inv * w);
                        block_store<uint16_t, EPT>(row_normed + c, out);
                    }
                    if (tid == 0) {
                        for (int i = tail_start; i < ncols; i++) {
                            float v = row_hidden[i] * rms_inv * weight[i];
                            uint32_t bits = sycl::bit_cast<uint32_t>(v);
                            uint32_t bias = 0x7FFFu + ((bits >> 16) & 1u);
                            row_normed[i] =
                                static_cast<unsigned short>((bits + bias) >> 16);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_fused_add_rms_norm_f32_bf16out error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd_fused_add_rms_norm_f32_bf16out error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr,
            "[LAIATH] esimd_fused_add_rms_norm_f32_bf16out unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD SLM-tiled transpose for GDN pre-conv reorder.
//
// Skill: intel-esimd-base, esimd-lsc-slm (SLM block_load/block_store).
//
// src[seq, qkv_dim] -> dst[qkv_dim, seq] (f32)
//
// Replaces the naive 1-work-item-per-element kernel whose strided
// src[t*qkv_dim+c] load was catastrophic under memory pressure
// (58x slowdown at 17 GB resident weights vs 1.7 GB weights observed in the
// fold=4 experiment). 64x64 float tile per work-group: phase 1 loads 2 src
// rows (64 contiguous floats each), stages to SLM; barrier; phase 2 reads
// SLM column-major via slm_gather, block_stores to dst.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_transpose_seq_chfirst_f32(
    const float* src, float* dst, int seq, int qkv_dim)
{
    try {
        auto& queue = get_queue();
        constexpr int TILE = 64;
        constexpr int THREADS_PER_WG = 32;
        constexpr int ROWS_PER_THREAD = 2;
        int tiles_t = (seq + TILE - 1) / TILE;
        int tiles_c = (qkv_dim + TILE - 1) / TILE;
        sycl::range<2> global{(size_t)tiles_c, (size_t)tiles_t * THREADS_PER_WG};
        sycl::range<2> local {(size_t)1,       (size_t)THREADS_PER_WG};

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(global, local),
                [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    constexpr int SLM_SIZE = TILE * TILE * (int)sizeof(float);
                    slm_init<SLM_SIZE>();

                    int tile_c = (int)it.get_group(0);
                    int tile_t = (int)it.get_group(1);
                    int tid    = (int)it.get_local_id(1);
                    int row_base = tile_t * TILE;
                    int col_base = tile_c * TILE;

                    int r0 = row_base + tid * ROWS_PER_THREAD;
                    int r1 = r0 + 1;
                    if (col_base + TILE <= qkv_dim) {
                        if (r0 < seq) {
                            simd<float, TILE> v0 = block_load<float, TILE>(
                                src + (uint64_t)r0 * qkv_dim + col_base);
                            uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 0) * TILE * sizeof(float));
                            slm_block_store<float, TILE>(slm_off, v0);
                        }
                        if (r1 < seq) {
                            simd<float, TILE> v1 = block_load<float, TILE>(
                                src + (uint64_t)r1 * qkv_dim + col_base);
                            uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 1) * TILE * sizeof(float));
                            slm_block_store<float, TILE>(slm_off, v1);
                        }
                    } else {
                        for (int rr = 0; rr < ROWS_PER_THREAD; rr++) {
                            int r = r0 + rr;
                            if (r >= seq) continue;
                            for (int cc = 0; cc < TILE && col_base + cc < qkv_dim; cc++) {
                                uint32_t slm_off = (uint32_t)(((tid * ROWS_PER_THREAD + rr) * TILE + cc) * sizeof(float));
                                simd<float, 1> v = block_load<float, 1>(src + (uint64_t)r * qkv_dim + col_base + cc);
                                slm_block_store<float, 1>(slm_off, v);
                            }
                        }
                    }

                    barrier();

                    int c0 = col_base + tid * ROWS_PER_THREAD;
                    int c1 = c0 + 1;
                    if (row_base + TILE <= seq) {
                        simd<uint32_t, TILE> row_ids(0, 1);
                        simd<uint32_t, TILE> offs0 = row_ids * (uint32_t)(TILE * sizeof(float))
                                                    + (uint32_t)(tid * ROWS_PER_THREAD + 0) * (uint32_t)sizeof(float);
                        simd<uint32_t, TILE> offs1 = row_ids * (uint32_t)(TILE * sizeof(float))
                                                    + (uint32_t)(tid * ROWS_PER_THREAD + 1) * (uint32_t)sizeof(float);
                        if (c0 < qkv_dim) {
                            simd<float, TILE> col0 = slm_gather<float, TILE>(offs0);
                            block_store<float, TILE>(dst + (uint64_t)c0 * seq + row_base, col0);
                        }
                        if (c1 < qkv_dim) {
                            simd<float, TILE> col1 = slm_gather<float, TILE>(offs1);
                            block_store<float, TILE>(dst + (uint64_t)c1 * seq + row_base, col1);
                        }
                    } else {
                        for (int cc = 0; cc < ROWS_PER_THREAD; cc++) {
                            int c = c0 + cc;
                            if (c >= qkv_dim) continue;
                            for (int rr = 0; rr < TILE && row_base + rr < seq; rr++) {
                                uint32_t slm_off = (uint32_t)((rr * TILE + (tid * ROWS_PER_THREAD + cc)) * sizeof(float));
                                simd<float, 1> v = slm_block_load<float, 1>(slm_off);
                                block_store<float, 1>(dst + (uint64_t)c * seq + row_base + rr, v);
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_transpose_seq_chfirst_f32 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_transpose_seq_chfirst_f32 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_transpose_seq_chfirst_f32 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD QKV split + expand: channels-first [qkv_dim, seq] -> seq-major Q/K/V.
//
// One thread owns (h, d, 64 consecutive tokens). Contiguous block_load of 64
// floats from src (one channel, 64 tokens) -> scatter to dst strided by
// n_v * s_k. Replaces the original kernel's naive 1-wi-per-output with 3
// scalar strided gathers per wi (58x slower at 17 GB resident weights).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_qkv_split_expand_seq(
    const float* src, float* q_exp, float* k_exp, float* v_out,
    int seq, int n_qk, int n_v, int s_k)
{
    try {
        if (n_qk <= 0 || n_v % n_qk != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_esimd_qkv_split_expand_seq: n_v %d not a multiple of n_qk %d\n",
                         n_v, n_qk);
            return -4;
        }
        auto& queue = get_queue();
        constexpr int EPT = 64;
        int nv_s_k = n_v * s_k;
        int t_tiles = (seq + EPT - 1) / EPT;
        sycl::range<3> global{(size_t)n_v, (size_t)s_k, (size_t)t_tiles};

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<3>(global),
                [=](sycl::id<3> id) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int hh    = (int)id[0];
                    int d     = (int)id[1];
                    int t0    = (int)id[2] * EPT;

                    int src_qk = hh % n_qk;
                    int q_ch = src_qk * s_k + d;
                    int k_ch = n_qk * s_k + src_qk * s_k + d;
                    int v_ch = 2 * n_qk * s_k + hh * s_k + d;

                    int dst_off0 = t0 * nv_s_k + hh * s_k + d;
                    simd<uint32_t, EPT> tvec(0, 1);
                    simd<uint32_t, EPT> dst_off_bytes = tvec * (uint32_t)(nv_s_k * sizeof(float))
                                                     + (uint32_t)(dst_off0 * sizeof(float));

                    if (t0 + EPT <= seq) {
                        simd<float, EPT> vq = block_load<float, EPT>(src + (uint64_t)q_ch * seq + t0);
                        simd<float, EPT> vk = block_load<float, EPT>(src + (uint64_t)k_ch * seq + t0);
                        simd<float, EPT> vv = block_load<float, EPT>(src + (uint64_t)v_ch * seq + t0);
                        scatter<float, EPT>(q_exp, dst_off_bytes, vq);
                        scatter<float, EPT>(k_exp, dst_off_bytes, vk);
                        scatter<float, EPT>(v_out, dst_off_bytes, vv);
                    } else {
                        int tail = seq - t0;
                        for (int i = 0; i < tail; i++) {
                            float q_v = src[(uint64_t)q_ch * seq + t0 + i];
                            float k_v = src[(uint64_t)k_ch * seq + t0 + i];
                            float v_v = src[(uint64_t)v_ch * seq + t0 + i];
                            int dst_off_i = (t0 + i) * nv_s_k + hh * s_k + d;
                            q_exp[dst_off_i] = q_v;
                            k_exp[dst_off_i] = k_v;
                            v_out[dst_off_i] = v_v;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD qkv_split_expand v2: SLM-tiled transpose reused for Q/K/V.
//
// v1 had a strided 4 KB scatter<float, 64> on the dst side which stayed
// memory-pressure sensitive (108 ms/layer vs 17 ms at fold=4). This version
// follows the step-5 transpose pattern — load a 64x64 src tile, stage in
// SLM, emit contiguous block_stores — so both src reads and dst writes are
// fully coalesced. Q and K reuse the same SLM tile to emit all head copies
// (n_v = rep*n_qk, so each src head writes to dst cols [r*q_dim, (r+1)*q_dim)
// for r in [0, rep)). V is a plain transpose over its own channel range.
// ============================================================================

// Shared helper: transpose src[n_ch, seq] -> dst[seq, dst_row_stride], writing
// to columns [dst_col_base .. dst_col_base + n_ch). When dup_col_offset >= 0,
// also writes the same tile to columns [dup_col_offset .. dup_col_offset + n_ch)
// (used to emit the duplicated Q/K head-halves in a single pass).
static int launch_transpose_chfirst_to_seq_f32(
    sycl::queue& queue,
    const float* src,
    float* dst,
    int n_ch,
    int seq,
    int dst_row_stride,
    int dst_col_base,
    int dup_col_offset)
{
    constexpr int TILE = 64;
    constexpr int THREADS_PER_WG = 32;
    constexpr int ROWS_PER_THREAD = 2;
    int tiles_t = (seq + TILE - 1) / TILE;
    int tiles_c = (n_ch + TILE - 1) / TILE;
    sycl::range<2> global{(size_t)tiles_c, (size_t)tiles_t * THREADS_PER_WG};
    sycl::range<2> local {(size_t)1,       (size_t)THREADS_PER_WG};

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                constexpr int SLM_SIZE = TILE * TILE * (int)sizeof(float);
                slm_init<SLM_SIZE>();

                int tile_c  = (int)it.get_group(0);
                int tile_t  = (int)it.get_group(1);
                int tid     = (int)it.get_local_id(1);
                int ch_base = tile_c * TILE;
                int t_base  = tile_t * TILE;

                // Phase 1: each thread loads 2 channels x 64 tokens from src,
                // stores to SLM at [c_in_tile, t_in_tile] (row-major, stride TILE).
                int c0 = ch_base + tid * ROWS_PER_THREAD;
                int c1 = c0 + 1;
                bool seq_fullrow = (t_base + TILE <= seq);
                if (seq_fullrow) {
                    if (c0 < n_ch) {
                        simd<float, TILE> v0 = block_load<float, TILE>(
                            src + (uint64_t)c0 * seq + t_base);
                        uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 0) * TILE * sizeof(float));
                        slm_block_store<float, TILE>(slm_off, v0);
                    }
                    if (c1 < n_ch) {
                        simd<float, TILE> v1 = block_load<float, TILE>(
                            src + (uint64_t)c1 * seq + t_base);
                        uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 1) * TILE * sizeof(float));
                        slm_block_store<float, TILE>(slm_off, v1);
                    }
                } else {
                    int t_len = seq - t_base;
                    for (int rr = 0; rr < ROWS_PER_THREAD; rr++) {
                        int c = c0 + rr;
                        if (c >= n_ch) continue;
                        for (int tt = 0; tt < t_len; tt++) {
                            simd<float, 1> v = block_load<float, 1>(src + (uint64_t)c * seq + t_base + tt);
                            uint32_t slm_off = (uint32_t)(((tid * ROWS_PER_THREAD + rr) * TILE + tt) * sizeof(float));
                            slm_block_store<float, 1>(slm_off, v);
                        }
                    }
                }

                barrier();

                // Phase 2: each thread emits 2 tokens. For token t_in_tile,
                // gather SLM column [all c_in_tile][t_in_tile] at stride TILE,
                // producing 64 channel values -> block_store contiguous to
                // dst[t * dst_row_stride + base_col + ch_base]. If dup_col_offset
                // >= 0, also block_store to the duplicated column range.
                int t0 = t_base + tid * ROWS_PER_THREAD;
                int t1 = t0 + 1;
                bool ch_fullrow = (ch_base + TILE <= n_ch);
                if (ch_fullrow) {
                    simd<uint32_t, TILE> c_ids(0, 1);
                    simd<uint32_t, TILE> offs0 = c_ids * (uint32_t)(TILE * sizeof(float))
                                                + (uint32_t)(tid * ROWS_PER_THREAD + 0) * (uint32_t)sizeof(float);
                    simd<uint32_t, TILE> offs1 = c_ids * (uint32_t)(TILE * sizeof(float))
                                                + (uint32_t)(tid * ROWS_PER_THREAD + 1) * (uint32_t)sizeof(float);
                    if (t0 < seq) {
                        simd<float, TILE> row0 = slm_gather<float, TILE>(offs0);
                        block_store<float, TILE>(dst + (uint64_t)t0 * dst_row_stride + dst_col_base + ch_base, row0);
                        if (dup_col_offset >= 0) {
                            block_store<float, TILE>(dst + (uint64_t)t0 * dst_row_stride + dup_col_offset + ch_base, row0);
                        }
                    }
                    if (t1 < seq) {
                        simd<float, TILE> row1 = slm_gather<float, TILE>(offs1);
                        block_store<float, TILE>(dst + (uint64_t)t1 * dst_row_stride + dst_col_base + ch_base, row1);
                        if (dup_col_offset >= 0) {
                            block_store<float, TILE>(dst + (uint64_t)t1 * dst_row_stride + dup_col_offset + ch_base, row1);
                        }
                    }
                } else {
                    int c_len = n_ch - ch_base;
                    for (int tr = 0; tr < ROWS_PER_THREAD; tr++) {
                        int t = t0 + tr;
                        if (t >= seq) continue;
                        for (int cc = 0; cc < c_len; cc++) {
                            uint32_t slm_off = (uint32_t)((cc * TILE + (tid * ROWS_PER_THREAD + tr)) * sizeof(float));
                            simd<float, 1> v = slm_block_load<float, 1>(slm_off);
                            block_store<float, 1>(dst + (uint64_t)t * dst_row_stride + dst_col_base + ch_base + cc, v);
                            if (dup_col_offset >= 0) {
                                block_store<float, 1>(dst + (uint64_t)t * dst_row_stride + dup_col_offset + ch_base + cc, v);
                            }
                        }
                    }
                }
            });
    });
    return 0;
}

extern "C" LAIATH_API
int laiath_esimd_qkv_split_expand_seq_v2(
    const float* src, float* q_exp, float* k_exp, float* v_out,
    int seq, int n_qk, int n_v, int s_k)
{
    try {
        auto& queue = get_queue();
        int q_dim = n_qk * s_k;
        int v_dim = n_v * s_k;
        int rep   = (n_qk > 0) ? (n_v / n_qk) : 0;
        // The SLM-tiled fast path needs only that the dst head axis be an exact
        // tiling of the src head axis (n_v == rep*n_qk); the per-r column ranges
        // are then [r*q_dim, (r+1)*q_dim). Non-divisible layouts fall back to v1.
        // ORDERING IS LOAD-BEARING: `rep < 1` must stay the FIRST operand. n_qk==0
        // yields rep==0 above, so it short-circuits the `n_v % n_qk` divide-by-zero.
        if (rep < 1 || n_v % n_qk != 0) {
            return laiath_esimd_qkv_split_expand_seq(src, q_exp, k_exp, v_out,
                                                     seq, n_qk, n_v, s_k);
        }

        // V: transpose src_v[v_dim, seq] -> v_out[seq, v_dim]. No duplication.
        int rc = launch_transpose_chfirst_to_seq_f32(
            queue, src + (uint64_t)2 * q_dim * seq, v_out,
            /*n_ch=*/v_dim, /*seq=*/seq,
            /*dst_row_stride=*/v_dim, /*dst_col_base=*/0,
            /*dup_col_offset=*/-1);
        if (rc != 0) return rc;

        // Q and K: emit the `rep` tiled copies two-at-a-time, reusing the
        // existing single-launch base+dup capability. ceil(rep/2) launches
        // per tensor.
        for (int r = 0; r < rep; r += 2) {
            int dup = (r + 1 < rep) ? (r + 1) * q_dim : -1;
            rc = launch_transpose_chfirst_to_seq_f32(
                queue, src, q_exp,
                /*n_ch=*/q_dim, /*seq=*/seq,
                /*dst_row_stride=*/v_dim, /*dst_col_base=*/r * q_dim,
                /*dup_col_offset=*/dup);
            if (rc != 0) return rc;
            rc = launch_transpose_chfirst_to_seq_f32(
                queue, src + (uint64_t)q_dim * seq, k_exp,
                /*n_ch=*/q_dim, /*seq=*/seq,
                /*dst_row_stride=*/v_dim, /*dst_col_base=*/r * q_dim,
                /*dup_col_offset=*/dup);
            if (rc != 0) return rc;
        }
        return rc;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_v2 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_v2 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_v2 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Fused GDN f32 prefill prep (kernel_optimizer r7 node 3, config c4)
// ============================================================================
// One launch replaces the f32 prefill chain
//   transpose_seq_chfirst_f32 -> conv1d_depthwise[_with_state] -> esimd_silu
//   -> qkv_split_expand_seq_v2 (+ the chunk-1 gdn_save_conv_state)
// bit-exactly: qkv [seq, C] seq-major in, q_exp/k_exp [seq, n_v*s_k] (GQA
// repeat), v [seq, n_v*s_k] out, and conv_state [C, 3] replaced by the last 3
// pre-conv tokens (read first as history when has_state=1).
// Arithmetic order matches the chain: fenced w*x products added in tap order,
// ESIMD exp, IEEE divide. Thread = W channels x T tokens; only the run==0
// thread of a channel strip reads the old history from conv_state and writes
// the new one, so the in-place update has no cross-thread race.
// Returns 0 when launched, 1 when the shape is unsupported (caller falls back
// to the chain), negative on a SYCL error.
namespace gdnprep {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#pragma clang fp reciprocal(off)

using namespace sycl::ext::intel::esimd;
using sycl::ext::intel::esimd::cache_hint;

static constexpr int GP_W = 32;  // channels per thread
static constexpr int GP_T = 4;   // tokens per thread
static constexpr int GP_B = 4;   // rows loaded per batch

template <int W>
static inline simd<float, W> ldP(const float* p) SYCL_ESIMD_FUNCTION {
  if constexpr (W <= 64) {
    return block_load<float, W>(p);
  } else {
    simd<float, W> r;
#pragma unroll
    for (int i = 0; i < W / 64; ++i) r.template select<64, 1>(i * 64) = block_load<float, 64>(p + i * 64);
    return r;
  }
}

// output store: L1 write_through / L3 write_back
template <int N>
static inline void st_hint(float* p, simd<float, N> v) SYCL_ESIMD_FUNCTION {
  block_store<float, N>(p, v, properties{cache_hint_L1<cache_hint::write_through>,
                                         cache_hint_L2<cache_hint::write_back>, alignment<4>});
}

template <int W>
static inline void stW(float* p, simd<float, W> v) SYCL_ESIMD_FUNCTION {
  if constexpr (W <= 64) {
    st_hint<W>(p, v);
  } else {
#pragma unroll
    for (int i = 0; i < W / 64; ++i) st_hint<64>(p + i * 64, v.template select<64, 1>(i * 64));
  }
}

template <int W, int T, int B>
static int launch(sycl::queue& q, const float* qkv, const float* cw, float* cs,
                  int has_state, float* q_exp, float* k_exp, float* v, int seq,
                  int C, int n_qk, int n_v, int s_k, int ks) {
  if (seq < 3 || ks != 4 || n_qk <= 0 || n_v % n_qk != 0 || s_k % W != 0) return 1;
  const int qd = n_qk * s_k, vd = n_v * s_k, rep = n_v / n_qk;
  if (C != 2 * qd + vd || C % W != 0) return 1;
  const int nstrip = C / W, nrun = (seq + T - 1) / T;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<2>(nrun, nstrip),
        [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#pragma clang fp reciprocal(off)
      const int run = (int)id[0], strip = (int)id[1];
      const int c0 = strip * W, t0 = run * T;
      const int t1 = (t0 + T < seq) ? t0 + T : seq;
      const size_t Cs = (size_t)C;
      const int zi = ks - 4;            // runtime zero (ks==4 validated by the host)
      const float zf = (float)zi;       // runtime +0.0f
      // weights [C,4]: W channels -> 4W contiguous floats
      simd<float, 4 * W> wr;
#pragma unroll
      for (int m = 0; m < 4; ++m)
        wr.template select<W, 1>(m * W) = ldP<W>(cw + (size_t)c0 * 4 + m * W);
      simd<float, W> w0 = wr.template select<W, 4>(0), w1 = wr.template select<W, 4>(1),
                     w2 = wr.template select<W, 4>(2), w3 = wr.template select<W, 4>(3);
      // halo: previous 3 tokens from qkv, else the old history, else zeros
      simd<float, W> xm3 = 0.f, xm2 = 0.f, xm1 = 0.f;
      if (t0 > 0) {
        xm3 = ldP<W>(qkv + (size_t)(t0 - 3) * Cs + c0);
        xm2 = ldP<W>(qkv + (size_t)(t0 - 2) * Cs + c0);
        xm1 = ldP<W>(qkv + (size_t)(t0 - 1) * Cs + c0);
      } else if (has_state) {
        simd<float, 3 * W> hs;
#pragma unroll
        for (int m = 0; m < 3; ++m)
          hs.template select<W, 1>(m * W) = ldP<W>(cs + (size_t)c0 * 3 + m * W);
        xm3 = hs.template select<W, 3>(0);
        xm2 = hs.template select<W, 3>(1);
        xm1 = hs.template select<W, 3>(2);
      }
      float* dst; int nrep;
      if (c0 < qd) { dst = q_exp + c0; nrep = rep; }
      else if (c0 < 2 * qd) { dst = k_exp + (c0 - qd); nrep = rep; }
      else { dst = v + (c0 - 2 * qd); nrep = 1; }

      auto step = [&](simd<float, W> x, int t) SYCL_ESIMD_FUNCTION {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#pragma clang fp reciprocal(off)
        simd<float, W> acc;
        // xor with a runtime zero keeps each product rounded on its own
        auto fence = [&](simd<float, W> p) SYCL_ESIMD_FUNCTION {
          simd<int, W> b = p.template bit_cast_view<int>();
          b ^= zi;
          return simd<float, W>(b.template bit_cast_view<float>());
        };
        acc = zf + fence(w0 * xm3);
        acc = acc + fence(w1 * xm2);
        acc = acc + fence(w2 * xm1);
        acc = acc + fence(w3 * x);
        simd<float, W> den = 1.0f + exp(-acc);
        simd<float, W> y;
#pragma unroll
        for (int i = 0; i < W; ++i) y[i] = (float)acc[i] / (float)den[i];
        float* d = dst + (size_t)t * vd;
        for (int r = 0; r < nrep; ++r) stW<W>(d + (size_t)r * qd, y);
        xm3 = xm2; xm2 = xm1; xm1 = x;
      };

      int t = t0;
      for (; t + B <= t1; t += B) {
        simd<float, W * B> xb;
#pragma unroll
        for (int j = 0; j < B; ++j)
          xb.template select<W, 1>(j * W) = ldP<W>(qkv + (size_t)(t + j) * Cs + c0);
#pragma unroll
        for (int j = 0; j < B; ++j) step(xb.template select<W, 1>(j * W), t + j);
      }
      for (; t < t1; ++t) step(ldP<W>(qkv + (size_t)t * Cs + c0), t);

      if (run == 0) {  // new history = last 3 pre-conv tokens (after history was read)
        simd<float, 3 * W> ns;
#pragma unroll
        for (int i = 0; i < 3; ++i)
          ns.template select<W, 3>(i) = ldP<W>(qkv + (size_t)(seq - 3 + i) * Cs + c0);
#pragma unroll
        for (int m = 0; m < 3; ++m)
          block_store<float, W>(cs + (size_t)c0 * 3 + m * W, ns.template select<W, 1>(m * W));
      }
    });
  });
  return 0;
}
}  // namespace gdnprep

extern "C" LAIATH_API
int laiath_esimd_gdn_prep_f32(const float* qkv, const float* conv_w, float* conv_state,
                              int has_state, float* q_exp, float* k_exp, float* v_out,
                              int seq, int qkv_dim, int n_qk, int n_v, int s_k,
                              int kernel_size)
{
    try {
        auto& queue = get_queue();
        return gdnprep::launch<gdnprep::GP_W, gdnprep::GP_T, gdnprep::GP_B>(
            queue, qkv, conv_w, conv_state, has_state, q_exp, k_exp, v_out,
            seq, qkv_dim, n_qk, n_v, s_k, kernel_size);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_prep_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_prep_f32 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_prep_f32 unknown foreign exception\n");
        return -3;
    }
}
