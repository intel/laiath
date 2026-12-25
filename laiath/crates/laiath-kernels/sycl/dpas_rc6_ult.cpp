// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Gate-0 ULT for the GQA-6 cascade/batch decode design: does ESIMD
// `dpas<SystolicDepth=8, RepeatCount=RC, float, float, bf16, bf16>` emit
// CORRECT code for RC != 8 on this driver/GPU?
//
// Context: oneAPI's `xmx/dpas.hpp::verify_repeat_count` allows RC in 1..8 for
// plain `dpas` (the 4/8-only restriction is DPASW-only), but every `dpas<>` in
// the LAIATH sycl tree is `<8, 8, ...>` and the project's own S-108 skill says
// "XE2: RC=8 fixed". This ULT is the mechanical tie-breaker gating Plan A
// (MTILE = qpk = 6, zero padding) vs Plan B (MTILE = 8 + row-clamp masking).
// See the qwen38 GQA6 cascade batch-decode kernel design (2026-08-20), §2.4.
//
// Operand layout is copied verbatim from submit_cascade_dpas_phase1's QK GEMM
// (sdp_cascade_shared_lgrf.cpp:272-360) so a PASS here transfers directly:
//   A (`qt[kt]`)   : simd<bf16, RC*16>, A[m*16 + k]                  = Q[m][k]
//   B (`b`)        : simd<bf16, 16*16>, VNNI: B[(k/2)*32 + n*2 + k%2] = K[n][k]
//   acc/result     : simd<float, RC*16>, C[m*16 + n]
//   => C[m][n] = sum_{k<16} A[m][k] * B[n][k]
//
// Standalone by design: it has its own main() and is NOT part of the kernels DLL
// build — build.rs enumerates its sycl sources explicitly (no glob), so dropping
// this file into sycl/ does not pull it into the engine. (It does invalidate the
// `cargo:rerun-if-changed=sycl/` fingerprint, i.e. costs one kernels rebuild.)
//
// Build/run (git bash; the -L is what `setvars.bat` would otherwise set via LIB,
// without it the link fails with `LNK1104: cannot open file 'libmmd.lib'`):
//   ONEAPI='C:\Program Files (x86)\Intel\oneAPI'
//   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//   # JIT (runs on whatever GPU is present)
//   icpx -fsycl -O2 "-L$ONEAPI\compiler\latest\lib" dpas_rc6_ult.cpp -o rc6.exe
//   # AOT per target: bmg/lnl = Xe2, ptl = Xe3. -doubleGRF matches the LGRF DLL.
//   icpx -fsycl -O2 "-L$ONEAPI\compiler\latest\lib" -fsycl-targets=spir64_gen \
//        -Xs "-device ptl -options -doubleGRF" dpas_rc6_ult.cpp -o rc6_ptl.exe
//
// Exit code 0 iff RC=6 passes both tests; grep `RC6_VERDICT:` for the verdict.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using bf16 = sycl::ext::oneapi::bfloat16;
using namespace sycl::ext::intel::esimd::xmx;

static constexpr int MMAX = 8;   // padded buffer M so all block_load/store widths
                                 // stay power-of-2 regardless of RC

// round-to-nearest-even f32 -> bf16 bits, and back, on the host. Generating the
// inputs as bf16-exact f32 makes the fp32 reference differ from DPAS ONLY by
// accumulation order, which is what we actually want to measure.
static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}
static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <int RC>
struct RunDpas {
    // one ESIMD thread; the whole point is the single dpas instruction.
    static void go(sycl::queue& q, const uint16_t* a_bits, const uint16_t* b_bits,
                   float* out) {
        q.submit([&](sycl::handler& cgh) {
             cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                              [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                                  simd<uint16_t, MMAX * 16> araw =
                                      block_load<uint16_t, MMAX * 16>(a_bits);
                                  simd<uint16_t, 16 * 16> braw =
                                      block_load<uint16_t, 16 * 16>(b_bits);

                                  simd<bf16, RC * 16> a;
                                  simd<bf16, 16 * 16> b;
                                  b.template bit_cast_view<uint16_t>() = braw;
#pragma unroll
                                  for (int m = 0; m < RC; m++)
                                      a.template bit_cast_view<uint16_t>()
                                          .template select<16, 1>(m * 16) =
                                          araw.template select<16, 1>(m * 16);

                                  simd<float, RC * 16> acc = 0.0f;
                                  acc = dpas<8, RC, float, float, bf16, bf16>(acc, b, a);

                                  simd<float, MMAX * 16> ov = 0.0f;
#pragma unroll
                                  for (int m = 0; m < RC; m++)
                                      ov.template select<16, 1>(m * 16) =
                                          acc.template select<16, 1>(m * 16);
                                  block_store<float, MMAX * 16>(out, ov);
                              });
         }).wait();
    }
};

// Test 2 — CHAINED accumulation, which is the shape the real kernel actually
// uses: submit_cascade_dpas_phase1's QK GEMM issues KS = HD/16 = 16 dpas calls
// that all accumulate into ONE `sacc` (sdp_cascade_shared_lgrf.cpp:338-345).
// A single-call test cannot catch an RC-dependent bug in the accumulate-into-
// nonzero-acc path, and that is exactly the path Plan A depends on.
// A is [RC x 256], B is [256 x 16], both as KS=16 slabs of the single-call layout.
static constexpr int KSLABS = 16;
template <int RC>
struct RunDpasChain {
    static void go(sycl::queue& q, const uint16_t* a_bits, const uint16_t* b_bits,
                   float* out) {
        q.submit([&](sycl::handler& cgh) {
             cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                              [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                                  simd<float, RC * 16> acc = 0.0f;
#pragma unroll
                                  for (int kt = 0; kt < KSLABS; kt++) {
                                      simd<uint16_t, MMAX * 16> araw =
                                          block_load<uint16_t, MMAX * 16>(a_bits +
                                                                          kt * MMAX * 16);
                                      simd<uint16_t, 16 * 16> braw =
                                          block_load<uint16_t, 16 * 16>(b_bits + kt * 16 * 16);
                                      simd<bf16, RC * 16> a;
                                      simd<bf16, 16 * 16> b;
                                      b.template bit_cast_view<uint16_t>() = braw;
#pragma unroll
                                      for (int m = 0; m < RC; m++)
                                          a.template bit_cast_view<uint16_t>()
                                              .template select<16, 1>(m * 16) =
                                              araw.template select<16, 1>(m * 16);
                                      acc = dpas<8, RC, float, float, bf16, bf16>(acc, b, a);
                                  }
                                  simd<float, MMAX * 16> ov = 0.0f;
#pragma unroll
                                  for (int m = 0; m < RC; m++)
                                      ov.template select<16, 1>(m * 16) =
                                          acc.template select<16, 1>(m * 16);
                                  block_store<float, MMAX * 16>(out, ov);
                              });
         }).wait();
    }
};

// dispatch RC at runtime -> compile-time
static bool run_rc(sycl::queue& q, int rc, const uint16_t* a, const uint16_t* b, float* o) {
    switch (rc) {
        case 1: RunDpas<1>::go(q, a, b, o); return true;
        case 2: RunDpas<2>::go(q, a, b, o); return true;
        case 3: RunDpas<3>::go(q, a, b, o); return true;
        case 4: RunDpas<4>::go(q, a, b, o); return true;
        case 5: RunDpas<5>::go(q, a, b, o); return true;
        case 6: RunDpas<6>::go(q, a, b, o); return true;
        case 7: RunDpas<7>::go(q, a, b, o); return true;
        case 8: RunDpas<8>::go(q, a, b, o); return true;
        default: return false;
    }
}

static bool run_rc_chain(sycl::queue& q, int rc, const uint16_t* a, const uint16_t* b, float* o) {
    switch (rc) {
        case 2: RunDpasChain<2>::go(q, a, b, o); return true;
        case 4: RunDpasChain<4>::go(q, a, b, o); return true;
        case 6: RunDpasChain<6>::go(q, a, b, o); return true;
        case 8: RunDpasChain<8>::go(q, a, b, o); return true;
        default: return false;
    }
}

static const float TOL = 1.2e-5f;

// Shared checker for both tests. `nslab` = number of chained 16-wide K slabs
// (1 = single dpas call, KSLABS = the real kernel's QK accumulate chain).
// Returns PASS/FAIL and prints one line.
static bool check(sycl::queue& q, const char* tag, int RC, int nslab,
                  const uint16_t* a_bits, const uint16_t* b_bits, float* out,
                  const float (*Aref)[KSLABS * 16], const float (*Kref)[KSLABS * 16]) {
    auto launch = [&]() {
        if (nslab == 1) run_rc(q, RC, a_bits, b_bits, out);
        else            run_rc_chain(q, RC, a_bits, b_bits, out);
    };

    for (int i = 0; i < MMAX * 16; i++) out[i] = -1234.0f;
    launch();
    float first[MMAX * 16];
    for (int i = 0; i < MMAX * 16; i++) first[i] = out[i];

    for (int i = 0; i < MMAX * 16; i++) out[i] = -1234.0f;
    launch();

    bool det = true;
    for (int i = 0; i < MMAX * 16; i++)
        if (std::memcmp(&first[i], &out[i], 4) != 0) det = false;

    const int KTOT = nslab * 16;
    float max_diff = 0.0f, max_rel = 0.0f, max_abs_ref = 0.0f;
    // NEGATIVE CONTROL: max_diff == 0.0 is a physically plausible DPAS result
    // (16 bf16 products are fp32-exact and Xe accumulates before rounding), but
    // it is ALSO what a vacuous harness reports. So score the SAME output against
    // a deliberately wrong reference (B read K-major instead of N-major). If the
    // wrong reference also "matches", the check has no teeth and we FAIL.
    float ctl_max_diff = 0.0f;
    for (int m = 0; m < RC; m++)
        for (int n = 0; n < 16; n++) {
            double acc = 0.0, ctl = 0.0;
            for (int k = 0; k < KTOT; k++) {
                acc += (double)Aref[m][k] * (double)Kref[n][k];
                ctl += (double)Aref[m][k] * (double)Kref[k % 16][(n * 7 + k) % KTOT];
            }
            float ref = (float)acc, got = out[m * 16 + n];
            float d = std::fabs(got - ref);
            if (d > max_diff) max_diff = d;
            float den = std::fabs(ref) > 1e-6f ? std::fabs(ref) : 1e-6f;
            if (d / den > max_rel) max_rel = d / den;
            if (std::fabs(ref) > max_abs_ref) max_abs_ref = std::fabs(ref);
            float cd = std::fabs(got - (float)ctl);
            if (cd > ctl_max_diff) ctl_max_diff = cd;
        }

    // rows >= RC must be left at the 0.0f the kernel pre-initialized them to:
    // this is what proves position 2 of dpas<8, RC, ...> really is RepeatCount
    // (the S-108 skill documents the args as dpas<RC, SD, ...>, i.e. swapped).
    bool clean_tail = true;
    for (int i = RC * 16; i < MMAX * 16; i++)
        if (out[i] != 0.0f) clean_tail = false;

    bool pass = (max_diff <= TOL) && det && clean_tail && (ctl_max_diff > TOL) &&
                (max_abs_ref > 1e-3f);
    std::printf("%-8s RC=%d K=%3d: max_diff=%.3e max_rel=%.3e det=%s tail=%s "
                "|max_ref|=%.4f neg_ctl=%.3e -> %s\n",
                tag, RC, KTOT, max_diff, max_rel, det ? "OK" : "DIVERGED",
                clean_tail ? "OK" : "DIRTY", max_abs_ref, ctl_max_diff,
                pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    auto dev = q.get_device();
    std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    std::printf("driver: %s\n\n", dev.get_info<sycl::info::device::driver_version>().c_str());

    const int AN = KSLABS * MMAX * 16;
    const int BN = KSLABS * 16 * 16;
    uint16_t* a_bits = sycl::malloc_shared<uint16_t>(AN, q);
    uint16_t* b_bits = sycl::malloc_shared<uint16_t>(BN, q);
    float*    out    = sycl::malloc_shared<float>(MMAX * 16, q);

    // A[m][k], K[n][k] over the FULL K=256 axis, values in [-0.5, 0.5] and
    // bf16-exact, so the fp32 reference differs from DPAS only by accumulation
    // order. Slab kt holds K columns [kt*16, kt*16+16) in the single-call layout.
    static float Aref[MMAX][KSLABS * 16];
    static float Kref[16][KSLABS * 16];
    uint32_t seed = 12345u;
    auto lcg = [&seed]() { seed = seed * 1664525u + 1013904223u; return seed; };
    auto gen = [&]() {
        float v = ((float)(lcg() >> 8) / 16777216.0f) - 0.5f;
        return f32_to_bf16_bits(v);
    };
    for (int kt = 0; kt < KSLABS; kt++) {
        for (int m = 0; m < MMAX; m++)
            for (int k = 0; k < 16; k++) {
                uint16_t bits = gen();
                a_bits[kt * MMAX * 16 + m * 16 + k] = bits;
                Aref[m][kt * 16 + k] = bf16_bits_to_f32(bits);
            }
        for (int n = 0; n < 16; n++)
            for (int k = 0; k < 16; k++) {
                uint16_t bits = gen();
                // VNNI B layout, verbatim from the cascade QK B-operand:
                //   B[(k/2)*32 + n*2 + (k%2)] = K[n][k]
                b_bits[kt * 16 * 16 + (k / 2) * 32 + n * 2 + (k % 2)] = bits;
                Kref[n][kt * 16 + k] = bf16_bits_to_f32(bits);
            }
    }

    const int rcs[] = {2, 4, 6, 8};
    bool all_pass = true, rc6_pass = true;

    std::printf("-- Test 1: single dpas call, K=16 --\n");
    for (int ri = 0; ri < 4; ri++) {
        bool p = check(q, "single", rcs[ri], 1, a_bits, b_bits, out, Aref, Kref);
        all_pass &= p;
        if (rcs[ri] == 6) rc6_pass &= p;
    }
    std::printf("\n-- Test 2: %d chained dpas calls into one acc, K=%d "
                "(the real QK GEMM shape) --\n", KSLABS, KSLABS * 16);
    for (int ri = 0; ri < 4; ri++) {
        bool p = check(q, "chain", rcs[ri], KSLABS, a_bits, b_bits, out, Aref, Kref);
        all_pass &= p;
        if (rcs[ri] == 6) rc6_pass &= p;
    }

    std::printf("\nRC6_VERDICT: %s\n", rc6_pass ? "PASS" : "FAIL");
    std::printf("ALL_RC_VERDICT: %s\n", all_pass ? "PASS" : "FAIL");

    sycl::free(a_bits, q);
    sycl::free(b_bits, q);
    sycl::free(out, q);
    return rc6_pass ? 0 : 1;
}
